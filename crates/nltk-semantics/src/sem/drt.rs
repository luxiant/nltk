//! Discourse Representation Theory (DRT): value-owned `DrtExpression` / `DRS` AST,
//! `DrtParser`, deterministic alpha-conversion and DRS merge, FOL translation, bounded
//! anaphora resolution (CVE-2026-12873), equality elimination, and pure-text ASCII box formatting.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use std::hash::{Hash, Hasher};

use nltk_resf_core::logic::{
    DEFAULT_MAX_BETA_STEPS, DEFAULT_MAX_EXPR_NODES, Expression, Variable, unique_variable,
};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::SemanticsLimits;

// DD:DQ-139 — Eliminate global mutable counters in DRT and enforce SemanticsLimits bounds.
// DD:DQ-142 — Implement value-owned DrtExpression, DRS, DrtParser, simplify, alpha_convert, fol, resolve_anaphora, and pretty_format.
// DD:rej:gui-and-plotting — Exclude Tkinter GUI DrsDrawer / DRS::draw().

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Standalone Discourse Representation Structure `(refs, conds, consequent)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DRS {
    /// Discourse referents introduced by this DRS.
    pub refs: Vec<Variable>,
    /// Conditions asserted within this DRS.
    pub conds: Vec<DrtExpression>,
    /// Optional implicational consequent DRS (`(DRS -> consequent)`).
    pub consequent: Option<Box<DrtExpression>>,
}

impl DRS {
    /// Construct a simple DRS `(refs, conds)` without a consequent.
    pub fn new(refs: Vec<Variable>, conds: Vec<DrtExpression>) -> Self {
        Self {
            refs,
            conds,
            consequent: None,
        }
    }

    /// Attach an implicational consequent to this DRS.
    pub fn with_consequent(mut self, consequent: DrtExpression) -> Self {
        self.consequent = Some(Box::new(consequent));
        self
    }

    /// Convert this [`DRS`] into a [`DrtExpression::DRS`].
    pub fn into_expr(self) -> DrtExpression {
        DrtExpression::DRS {
            refs: self.refs,
            conds: self.conds,
            consequent: self.consequent,
        }
    }
}

impl From<DRS> for DrtExpression {
    fn from(drs: DRS) -> Self {
        drs.into_expr()
    }
}

impl fmt::Display for DRS {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.clone().into_expr())
    }
}

/// Value-owned, thread-safe Discourse Representation Theory AST.
///
/// Equality (`Eq`), ordering (`Ord`), and hashing (`Hash`) operate modulo alpha-renaming
/// of bound discourse referents and lambda variables.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DrtExpression {
    /// Discourse Representation Structure `([refs], [conds])` with optional `-> consequent`.
    DRS {
        /// Discourse referents.
        refs: Vec<Variable>,
        /// DRS conditions.
        conds: Vec<DrtExpression>,
        /// Optional implicational consequent.
        consequent: Option<Box<DrtExpression>>,
    },
    /// DRS merge concatenation `(first + second)` with optional `-> consequent`.
    Concat {
        /// Left DRS operand.
        first: Box<DrtExpression>,
        /// Right DRS operand.
        second: Box<DrtExpression>,
        /// Optional implicational consequent.
        consequent: Option<Box<DrtExpression>>,
    },
    /// Individual variable (`x`, `y1`, `z`).
    IndividualVariable(Variable),
    /// Event variable (`e`, `e0`).
    EventVariable(Variable),
    /// Function variable (`P`, `Q`, `F1`).
    FunctionVariable(Variable),
    /// Non-logical constant (`john`, `walk`, `PRO`).
    Constant(Variable),
    /// Function/predicate application `function(argument)`.
    Application {
        /// Function expression.
        function: Box<DrtExpression>,
        /// Argument expression.
        argument: Box<DrtExpression>,
    },
    /// Lambda abstraction `\variable.term`.
    Lambda {
        /// Bound variable.
        variable: Variable,
        /// Abstraction body.
        term: Box<DrtExpression>,
    },
    /// Negation `-term`.
    Negated(Box<DrtExpression>),
    /// Conjunction `(first & second)`.
    And {
        /// Left operand.
        first: Box<DrtExpression>,
        /// Right operand.
        second: Box<DrtExpression>,
    },
    /// Disjunction `(first | second)`.
    Or {
        /// Left operand.
        first: Box<DrtExpression>,
        /// Right operand.
        second: Box<DrtExpression>,
    },
    /// Implication `(first -> second)`.
    Imp {
        /// Antecedent.
        first: Box<DrtExpression>,
        /// Consequent.
        second: Box<DrtExpression>,
    },
    /// Biconditional `(first <-> second)`.
    Iff {
        /// Left operand.
        first: Box<DrtExpression>,
        /// Right operand.
        second: Box<DrtExpression>,
    },
    /// Equality `(first = second)`.
    Equality {
        /// Left operand.
        first: Box<DrtExpression>,
        /// Right operand.
        second: Box<DrtExpression>,
    },
    /// Labeled DRS proposition `prop(variable, drs)` parsed from `p:drs`.
    Proposition {
        /// Proposition label variable.
        variable: Variable,
        /// Embedded DRS expression.
        drs: Box<DrtExpression>,
    },
    /// Ambiguous candidate antecedents produced by [`resolve_anaphora`].
    PossibleAntecedents(Vec<Variable>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum DrtVarKind {
    Individual,
    Event,
    Function,
    Constant,
}

impl DrtVarKind {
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

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CanonicalDrt<'a> {
    Bound(usize, DrtVarKind),
    Free(&'a str, DrtVarKind),
    Drs(
        Vec<DrtVarKind>,
        Vec<CanonicalDrt<'a>>,
        Option<Box<CanonicalDrt<'a>>>,
    ),
    Concat(
        Box<CanonicalDrt<'a>>,
        Box<CanonicalDrt<'a>>,
        Option<Box<CanonicalDrt<'a>>>,
    ),
    App(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    Lambda(DrtVarKind, Box<CanonicalDrt<'a>>),
    Negated(Box<CanonicalDrt<'a>>),
    And(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    Or(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    Imp(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    Iff(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    Eq(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    Prop(Box<CanonicalDrt<'a>>, Box<CanonicalDrt<'a>>),
    PossibleAntecedents(Vec<CanonicalDrt<'a>>),
}

impl DrtExpression {
    /// Construct the appropriate variable/constant [`DrtExpression`] for `var`.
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

    /// Construct a [`DrtExpression::Application`].
    pub fn apply(function: Self, argument: Self) -> Self {
        Self::Application {
            function: Box::new(function),
            argument: Box::new(argument),
        }
    }

    /// Construct a [`DrtExpression::Concat`] merge `(self + other)`.
    pub fn concat(self, other: Self) -> Self {
        Self::Concat {
            first: Box::new(self),
            second: Box::new(other),
            consequent: None,
        }
    }

    /// Parse a DRT expression string using default [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        DrtParser::new().parse(input)
    }

    /// Parse a DRT expression string enforcing `limits.max_drs_depth()`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string_with_limits(input: &str, limits: &SemanticsLimits) -> Result<Self> {
        DrtParser::with_limits(*limits).parse(input)
    }

    /// Return `true` if this expression is an atomic variable or constant.
    pub fn is_variable_expr(&self) -> bool {
        matches!(
            self,
            Self::IndividualVariable(_)
                | Self::EventVariable(_)
                | Self::FunctionVariable(_)
                | Self::Constant(_)
        )
    }

    /// Borrow the underlying [`Variable`] if this is an atomic variable or constant.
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

    /// Return `true` if `self` is a pronoun application of the form `PRO(x)` where `x` is an
    /// individual or event variable.
    pub fn is_pronoun_function(&self) -> bool {
        if let Self::Application { function, argument } = self
            && let Some(func_var) = function.as_variable()
            && func_var.name() == "PRO"
        {
            return matches!(
                argument.as_ref(),
                Self::IndividualVariable(_) | Self::EventVariable(_)
            );
        }
        false
    }

    /// Count total AST nodes iteratively.
    pub fn node_count(&self) -> usize {
        let mut count = 0usize;
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            count += 1;
            match node {
                Self::DRS {
                    conds, consequent, ..
                } => {
                    for c in conds {
                        stack.push(c);
                    }
                    if let Some(cons) = consequent {
                        stack.push(cons);
                    }
                }
                Self::Concat {
                    first,
                    second,
                    consequent,
                } => {
                    stack.push(first);
                    stack.push(second);
                    if let Some(cons) = consequent {
                        stack.push(cons);
                    }
                }
                Self::Application { function, argument } => {
                    stack.push(function);
                    stack.push(argument);
                }
                Self::Lambda { term, .. } | Self::Negated(term) => stack.push(term),
                Self::And { first, second }
                | Self::Or { first, second }
                | Self::Imp { first, second }
                | Self::Iff { first, second }
                | Self::Equality { first, second } => {
                    stack.push(first);
                    stack.push(second);
                }
                Self::Proposition { drs, .. } => stack.push(drs),
                Self::IndividualVariable(_)
                | Self::EventVariable(_)
                | Self::FunctionVariable(_)
                | Self::Constant(_)
                | Self::PossibleAntecedents(_) => {}
            }
        }
        count
    }

    /// Return discourse referents introduced by this expression.
    ///
    /// When `recursive` is `true`, also collects referents from nested subexpressions.
    pub fn get_refs(&self, recursive: bool) -> Vec<Variable> {
        match self {
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                let mut out = refs.clone();
                if recursive {
                    for c in conds {
                        out.extend(c.get_refs(true));
                    }
                    if let Some(cons) = consequent {
                        out.extend(cons.get_refs(true));
                    }
                }
                out
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let mut out = first.get_refs(recursive);
                out.extend(second.get_refs(recursive));
                if recursive && let Some(cons) = consequent {
                    out.extend(cons.get_refs(true));
                }
                out
            }
            Self::Lambda { variable, term } => {
                let mut out = vec![variable.clone()];
                if recursive {
                    out.extend(term.get_refs(true));
                }
                out
            }
            Self::Negated(term) => term.get_refs(recursive),
            Self::Proposition { drs, .. } => {
                if recursive {
                    drs.get_refs(true)
                } else {
                    Vec::new()
                }
            }
            Self::Application { function, argument } => {
                if recursive {
                    let mut out = function.get_refs(true);
                    out.extend(argument.get_refs(true));
                    out
                } else {
                    Vec::new()
                }
            }
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second }
            | Self::Equality { first, second } => {
                if recursive {
                    let mut out = first.get_refs(true);
                    out.extend(second.get_refs(true));
                    out
                } else {
                    Vec::new()
                }
            }
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_)
            | Self::PossibleAntecedents(_) => Vec::new(),
        }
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
            Self::PossibleAntecedents(vars) => {
                for v in vars {
                    out.insert(v.clone());
                }
            }
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                let mut inner = BTreeSet::new();
                for c in conds {
                    c.collect_free(&mut inner);
                }
                if let Some(cons) = consequent {
                    cons.collect_free(&mut inner);
                }
                for r in refs {
                    inner.remove(r);
                }
                out.extend(inner);
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let mut inner = BTreeSet::new();
                first.collect_free(&mut inner);
                second.collect_free(&mut inner);
                if let Some(cons) = consequent {
                    cons.collect_free(&mut inner);
                }
                for r in self.get_refs(false) {
                    inner.remove(&r);
                }
                out.extend(inner);
            }
            Self::Lambda { variable, term } => {
                let mut inner = BTreeSet::new();
                term.collect_free(&mut inner);
                inner.remove(variable);
                out.extend(inner);
            }
            Self::Application { function, argument } => {
                function.collect_free(out);
                argument.collect_free(out);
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
            Self::Proposition { variable, drs } => {
                if variable.is_variable() {
                    out.insert(variable.clone());
                }
                drs.collect_free(out);
            }
        }
    }

    /// Collect all bound variables (DRS referents and lambda binders) deterministically.
    pub fn bound(&self) -> BTreeSet<Variable> {
        self.get_refs(true).into_iter().collect()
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
            Self::PossibleAntecedents(vars) => {
                for v in vars {
                    out.insert(v.clone());
                }
            }
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                for r in refs {
                    out.insert(r.clone());
                }
                for c in conds {
                    c.collect_all_identifiers(out);
                }
                if let Some(cons) = consequent {
                    cons.collect_all_identifiers(out);
                }
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                first.collect_all_identifiers(out);
                second.collect_all_identifiers(out);
                if let Some(cons) = consequent {
                    cons.collect_all_identifiers(out);
                }
            }
            Self::Application { function, argument } => {
                function.collect_all_identifiers(out);
                argument.collect_all_identifiers(out);
            }
            Self::Lambda { variable, term } => {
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
            Self::Proposition { variable, drs } => {
                out.insert(variable.clone());
                drs.collect_all_identifiers(out);
            }
        }
    }

    /// Deterministically alpha-convert a [`Self::Lambda`] binder to `new_var`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn alpha_convert(&self, new_var: Variable) -> Result<Self> {
        if new_var.is_constant() {
            return Err(sem_err(format!(
                "cannot alpha-convert DRT binder to constant '{new_var}'"
            )));
        }
        match self {
            Self::Lambda { variable, term } => {
                let replacement = Self::from_variable(new_var.clone());
                Ok(Self::Lambda {
                    variable: new_var,
                    term: Box::new(term.replace(variable, &replacement, true, true)?),
                })
            }
            _ => Err(sem_err(format!(
                "cannot alpha-convert non-lambda DRT expression '{self}'"
            ))),
        }
    }

    /// Capture-avoiding substitution replacing `variable` with `expression`.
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
            Self::PossibleAntecedents(vars) => {
                let mut out = Vec::with_capacity(vars.len());
                for v in vars {
                    if v == variable {
                        if let Some(new_v) = expression.as_variable() {
                            out.push(new_v.clone());
                        } else {
                            out.push(v.clone());
                        }
                    } else {
                        out.push(v.clone());
                    }
                }
                Ok(Self::PossibleAntecedents(out))
            }
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                if let Some(pos) = refs.iter().position(|r| r == variable) {
                    if !replace_bound {
                        return Ok(self.clone());
                    }
                    let Some(new_var) = expression.as_variable() else {
                        return Err(sem_err(format!(
                            "cannot replace bound DRS referent '{variable}' with non-variable '{expression}'"
                        )));
                    };
                    let mut new_refs = refs.clone();
                    new_refs[pos] = new_var.clone();
                    let mut new_conds = Vec::with_capacity(conds.len());
                    for c in conds {
                        new_conds.push(c.replace_inner(
                            variable,
                            expression,
                            expr_free,
                            true,
                            alpha_convert,
                        )?);
                    }
                    let new_cons = match consequent {
                        Some(c) => Some(Box::new(c.replace_inner(
                            variable,
                            expression,
                            expr_free,
                            true,
                            alpha_convert,
                        )?)),
                        None => None,
                    };
                    return Ok(Self::DRS {
                        refs: new_refs,
                        conds: new_conds,
                        consequent: new_cons,
                    });
                }

                let mut active_refs = refs.clone();
                let mut active_conds = conds.clone();
                let mut active_cons = consequent.clone();

                if alpha_convert {
                    let collisions: Vec<Variable> = refs
                        .iter()
                        .filter(|r| expr_free.contains(*r))
                        .cloned()
                        .collect();
                    if !collisions.is_empty() {
                        let mut ignore = self.all_identifiers();
                        ignore.extend(expr_free.iter().cloned());
                        ignore.insert(variable.clone());
                        for old_ref in collisions {
                            let fresh = unique_variable(Some(&old_ref), &ignore)?;
                            ignore.insert(fresh.clone());
                            let fresh_expr = Self::from_variable(fresh.clone());
                            let mut fresh_free = BTreeSet::new();
                            fresh_free.insert(fresh.clone());
                            for r in &mut active_refs {
                                if r == &old_ref {
                                    *r = fresh.clone();
                                }
                            }
                            for c in &mut active_conds {
                                *c = c.replace_inner(
                                    &old_ref,
                                    &fresh_expr,
                                    &fresh_free,
                                    true,
                                    true,
                                )?;
                            }
                            if let Some(cons) = active_cons {
                                active_cons = Some(Box::new(cons.replace_inner(
                                    &old_ref,
                                    &fresh_expr,
                                    &fresh_free,
                                    true,
                                    true,
                                )?));
                            }
                        }
                    }
                }

                let mut new_conds = Vec::with_capacity(active_conds.len());
                for c in &active_conds {
                    new_conds.push(c.replace_inner(
                        variable,
                        expression,
                        expr_free,
                        replace_bound,
                        alpha_convert,
                    )?);
                }
                let new_cons = match active_cons {
                    Some(c) => Some(Box::new(c.replace_inner(
                        variable,
                        expression,
                        expr_free,
                        replace_bound,
                        alpha_convert,
                    )?)),
                    None => None,
                };
                Ok(Self::DRS {
                    refs: active_refs,
                    conds: new_conds,
                    consequent: new_cons,
                })
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let bound_refs = self.get_refs(false);
                if bound_refs.contains(variable) {
                    if !replace_bound {
                        return Ok(self.clone());
                    }
                    let f = first.replace_inner(
                        variable,
                        expression,
                        expr_free,
                        true,
                        alpha_convert,
                    )?;
                    let s = second.replace_inner(
                        variable,
                        expression,
                        expr_free,
                        true,
                        alpha_convert,
                    )?;
                    let c = match consequent {
                        Some(cons) => Some(Box::new(cons.replace_inner(
                            variable,
                            expression,
                            expr_free,
                            true,
                            alpha_convert,
                        )?)),
                        None => None,
                    };
                    return Ok(Self::Concat {
                        first: Box::new(f),
                        second: Box::new(s),
                        consequent: c,
                    });
                }

                let mut active_first = first.as_ref().clone();
                let mut active_second = second.as_ref().clone();
                let mut active_cons = consequent.clone();

                if alpha_convert {
                    let rec_refs: BTreeSet<Variable> = self.get_refs(true).into_iter().collect();
                    let collisions: Vec<Variable> =
                        rec_refs.intersection(expr_free).cloned().collect();
                    if !collisions.is_empty() {
                        let mut ignore = self.all_identifiers();
                        ignore.extend(expr_free.iter().cloned());
                        ignore.insert(variable.clone());
                        for old_ref in collisions {
                            let fresh = unique_variable(Some(&old_ref), &ignore)?;
                            ignore.insert(fresh.clone());
                            let fresh_expr = Self::from_variable(fresh.clone());
                            let mut fresh_free = BTreeSet::new();
                            fresh_free.insert(fresh.clone());
                            active_first = active_first.replace_inner(
                                &old_ref,
                                &fresh_expr,
                                &fresh_free,
                                true,
                                true,
                            )?;
                            active_second = active_second.replace_inner(
                                &old_ref,
                                &fresh_expr,
                                &fresh_free,
                                true,
                                true,
                            )?;
                            if let Some(cons) = active_cons {
                                active_cons = Some(Box::new(cons.replace_inner(
                                    &old_ref,
                                    &fresh_expr,
                                    &fresh_free,
                                    true,
                                    true,
                                )?));
                            }
                        }
                    }
                }

                let f = active_first.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?;
                let s = active_second.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?;
                let c = match active_cons {
                    Some(cons) => Some(Box::new(cons.replace_inner(
                        variable,
                        expression,
                        expr_free,
                        replace_bound,
                        alpha_convert,
                    )?)),
                    None => None,
                };
                Ok(Self::Concat {
                    first: Box::new(f),
                    second: Box::new(s),
                    consequent: c,
                })
            }
            Self::Lambda {
                variable: bound,
                term,
            } => {
                if bound == variable {
                    if !replace_bound {
                        return Ok(self.clone());
                    }
                    let Some(new_var) = expression.as_variable() else {
                        return Err(sem_err(format!(
                            "cannot replace bound lambda variable '{bound}' with non-variable '{expression}'"
                        )));
                    };
                    if new_var.is_constant() {
                        return Err(sem_err(format!(
                            "cannot replace bound lambda variable '{bound}' with constant '{new_var}'"
                        )));
                    }
                    let new_term =
                        term.replace_inner(variable, expression, expr_free, true, alpha_convert)?;
                    return Ok(Self::Lambda {
                        variable: new_var.clone(),
                        term: Box::new(new_term),
                    });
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
                    let renamed =
                        term.replace_inner(bound, &fresh_expr, &fresh_free, true, true)?;
                    (fresh, renamed)
                } else {
                    (bound.clone(), term.as_ref().clone())
                };

                let replaced = active_term.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?;
                Ok(Self::Lambda {
                    variable: active_bound,
                    term: Box::new(replaced),
                })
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
            Self::Proposition {
                variable: label,
                drs,
            } => {
                let new_label = if label == variable {
                    let Some(v) = expression.as_variable() else {
                        return Err(sem_err(
                            "can only replace a DRT proposition label with a variable",
                        ));
                    };
                    v.clone()
                } else {
                    label.clone()
                };
                Ok(Self::Proposition {
                    variable: new_label,
                    drs: Box::new(drs.replace_inner(
                        variable,
                        expression,
                        expr_free,
                        replace_bound,
                        alpha_convert,
                    )?),
                })
            }
        }
    }

    /// Perform bounded beta reduction and DRS `+` merge simplification.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn simplify(&self) -> Result<Self> {
        let mut steps = 0usize;
        self.simplify_inner(&mut steps)
    }

    fn simplify_inner(&self, steps: &mut usize) -> Result<Self> {
        if self.node_count() > DEFAULT_MAX_EXPR_NODES {
            return Err(sem_err(format!(
                "DRT simplification exceeded max expression nodes ({DEFAULT_MAX_EXPR_NODES})"
            )));
        }
        match self {
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_)
            | Self::PossibleAntecedents(_) => Ok(self.clone()),
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                let mut simp_conds = Vec::with_capacity(conds.len());
                for c in conds {
                    simp_conds.push(c.simplify_inner(steps)?);
                }
                let simp_cons = match consequent {
                    Some(c) => Some(Box::new(c.simplify_inner(steps)?)),
                    None => None,
                };
                Ok(Self::DRS {
                    refs: refs.clone(),
                    conds: simp_conds,
                    consequent: simp_cons,
                })
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let f = first.simplify_inner(steps)?;
                let mut s = second.simplify_inner(steps)?;
                let cons = match consequent {
                    Some(c) => Some(Box::new(c.simplify_inner(steps)?)),
                    None => None,
                };
                if let (
                    Self::DRS {
                        refs: r1,
                        conds: c1,
                        consequent: None,
                    },
                    Self::DRS {
                        consequent: None, ..
                    },
                ) = (&f, &s)
                {
                    let refs1: BTreeSet<Variable> = f.get_refs(true).into_iter().collect();
                    let refs2: BTreeSet<Variable> = s.get_refs(true).into_iter().collect();
                    let collisions: Vec<Variable> = refs1.intersection(&refs2).cloned().collect();
                    if !collisions.is_empty() {
                        let mut ignore = f.all_identifiers();
                        ignore.extend(s.all_identifiers());
                        for ref_var in collisions {
                            let fresh = unique_variable(Some(&ref_var), &ignore)?;
                            ignore.insert(fresh.clone());
                            s = s.replace(&ref_var, &Self::from_variable(fresh), true, true)?;
                        }
                    }
                    if let Self::DRS {
                        refs: r2,
                        conds: c2,
                        ..
                    } = s
                    {
                        let mut merged_refs = r1.clone();
                        merged_refs.extend(r2);
                        let mut merged_conds = c1.clone();
                        merged_conds.extend(c2);
                        return Ok(Self::DRS {
                            refs: merged_refs,
                            conds: merged_conds,
                            consequent: cons,
                        });
                    }
                }
                Ok(Self::Concat {
                    first: Box::new(f),
                    second: Box::new(s),
                    consequent: cons,
                })
            }
            Self::Application { function, argument } => {
                let mut current = Self::Application {
                    function: Box::new(function.simplify_inner(steps)?),
                    argument: Box::new(argument.simplify_inner(steps)?),
                };
                loop {
                    if current.node_count() > DEFAULT_MAX_EXPR_NODES {
                        return Err(sem_err(format!(
                            "DRT beta reduction exceeded max expression nodes ({DEFAULT_MAX_EXPR_NODES})"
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
                            if *steps > DEFAULT_MAX_BETA_STEPS {
                                return Err(sem_err(format!(
                                    "DRT beta reduction exceeded max steps ({DEFAULT_MAX_BETA_STEPS})"
                                )));
                            }
                            let subst = term.replace(&variable, &cur_arg, false, true)?;
                            current = subst.simplify_inner(steps)?;
                        }
                        other => {
                            return Ok(Self::Application {
                                function: Box::new(other),
                                argument: cur_arg,
                            });
                        }
                    }
                }
            }
            Self::Lambda { variable, term } => Ok(Self::Lambda {
                variable: variable.clone(),
                term: Box::new(term.simplify_inner(steps)?),
            }),
            Self::Negated(term) => Ok(Self::Negated(Box::new(term.simplify_inner(steps)?))),
            Self::And { first, second } => Ok(Self::And {
                first: Box::new(first.simplify_inner(steps)?),
                second: Box::new(second.simplify_inner(steps)?),
            }),
            Self::Or { first, second } => Ok(Self::Or {
                first: Box::new(first.simplify_inner(steps)?),
                second: Box::new(second.simplify_inner(steps)?),
            }),
            Self::Imp { first, second } => Ok(Self::Imp {
                first: Box::new(first.simplify_inner(steps)?),
                second: Box::new(second.simplify_inner(steps)?),
            }),
            Self::Iff { first, second } => Ok(Self::Iff {
                first: Box::new(first.simplify_inner(steps)?),
                second: Box::new(second.simplify_inner(steps)?),
            }),
            Self::Equality { first, second } => Ok(Self::Equality {
                first: Box::new(first.simplify_inner(steps)?),
                second: Box::new(second.simplify_inner(steps)?),
            }),
            Self::Proposition { variable, drs } => Ok(Self::Proposition {
                variable: variable.clone(),
                drs: Box::new(drs.simplify_inner(steps)?),
            }),
        }
    }

    /// Translate this DRT expression into a first-order logic [`Expression`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn fol(&self) -> Result<Expression> {
        match self {
            Self::IndividualVariable(v)
            | Self::EventVariable(v)
            | Self::FunctionVariable(v)
            | Self::Constant(v) => Ok(Expression::from_variable(v.clone())),
            Self::Application { function, argument } => {
                Ok(Expression::apply(function.fol()?, argument.fol()?))
            }
            Self::Lambda { variable, term } => Ok(Expression::Lambda {
                variable: variable.clone(),
                term: Box::new(term.fol()?),
            }),
            Self::Negated(term) => Ok(Expression::Negated(Box::new(term.fol()?))),
            Self::And { first, second } => Ok(Expression::And {
                first: Box::new(first.fol()?),
                second: Box::new(second.fol()?),
            }),
            Self::Or { first, second } => Ok(Expression::Or {
                first: Box::new(first.fol()?),
                second: Box::new(second.fol()?),
            }),
            Self::Imp { first, second } => Ok(Expression::Imp {
                first: Box::new(first.fol()?),
                second: Box::new(second.fol()?),
            }),
            Self::Iff { first, second } => Ok(Expression::Iff {
                first: Box::new(first.fol()?),
                second: Box::new(second.fol()?),
            }),
            Self::Equality { first, second } => Ok(Expression::Equality {
                first: Box::new(first.fol()?),
                second: Box::new(second.fol()?),
            }),
            Self::Proposition { drs, .. } => drs.fol(),
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let mut expr = Expression::And {
                    first: Box::new(first.fol()?),
                    second: Box::new(second.fol()?),
                };
                if let Some(cons) = consequent {
                    expr = Expression::Imp {
                        first: Box::new(expr),
                        second: Box::new(cons.fol()?),
                    };
                }
                Ok(expr)
            }
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                if let Some(cons) = consequent {
                    let mut accum: Option<Expression> = None;
                    for c in conds {
                        let c_fol = c.fol()?;
                        accum = Some(match accum {
                            None => c_fol,
                            Some(prev) => Expression::And {
                                first: Box::new(prev),
                                second: Box::new(c_fol),
                            },
                        });
                    }
                    let cons_fol = cons.fol()?;
                    let mut expr = match accum {
                        Some(ant) => Expression::Imp {
                            first: Box::new(ant),
                            second: Box::new(cons_fol),
                        },
                        None => cons_fol,
                    };
                    for r in refs.iter().rev() {
                        expr = Expression::All {
                            variable: r.clone(),
                            term: Box::new(expr),
                        };
                    }
                    Ok(expr)
                } else {
                    if conds.is_empty() {
                        return Err(sem_err("cannot convert DRS with no conditions to FOL"));
                    }
                    let mut iter = conds.iter();
                    // INVARIANT: `conds` was verified non-empty above.
                    let first = iter.next().expect("non-empty conds").fol()?;
                    let mut expr = first;
                    for c in iter {
                        expr = Expression::And {
                            first: Box::new(expr),
                            second: Box::new(c.fol()?),
                        };
                    }
                    let ordered = order_ref_vars(refs);
                    for r in ordered.into_iter().rev() {
                        expr = Expression::Exists {
                            variable: r,
                            term: Box::new(expr),
                        };
                    }
                    Ok(expr)
                }
            }
            Self::PossibleAntecedents(_) => Err(sem_err(
                "cannot convert unresolved anaphora PossibleAntecedents to FOL",
            )),
        }
    }

    /// Resolve `PRO(x)` anaphoric conditions using default [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn resolve_anaphora(&self) -> Result<Self> {
        resolve_anaphora(self)
    }

    /// Resolve `PRO(x)` anaphoric conditions enforcing `limits.max_anaphora_operations()`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn resolve_anaphora_with_limits(&self, limits: &SemanticsLimits) -> Result<Self> {
        resolve_anaphora_with_limits(self, limits)
    }

    /// Eliminate variable-variable equality conditions (`x = y`) inside DRS boxes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn eliminate_equality(&self) -> Result<Self> {
        match self {
            Self::DRS { .. } => {
                let mut current = self.clone();
                let mut i = 0usize;
                while let Self::DRS {
                    refs,
                    conds,
                    consequent,
                } = &current
                {
                    if i >= conds.len() {
                        break;
                    }
                    if let Self::Equality { first, second } = &conds[i]
                        && let (Some(v1), Some(v2)) = (first.as_variable(), second.as_variable())
                    {
                        let new_refs: Vec<Variable> =
                            refs.iter().filter(|r| *r != v2).cloned().collect();
                        let mut new_conds = Vec::with_capacity(conds.len() - 1);
                        new_conds.extend_from_slice(&conds[..i]);
                        new_conds.extend_from_slice(&conds[i + 1..]);
                        let mut next_drs = Self::DRS {
                            refs: new_refs,
                            conds: new_conds,
                            consequent: consequent.clone(),
                        };
                        if v2 != v1 {
                            next_drs = next_drs.replace(v2, first, false, false)?;
                            i = 0;
                        }
                        current = next_drs;
                        continue;
                    }
                    i += 1;
                }
                let Self::DRS {
                    refs,
                    conds,
                    consequent,
                } = current
                else {
                    return Ok(current);
                };
                let mut out_conds = Vec::with_capacity(conds.len());
                for c in conds {
                    let next_c = c.eliminate_equality()?;
                    let simp = next_c.simplify()?;
                    let is_empty_drs = matches!(
                        simp,
                        Self::DRS {
                            ref refs,
                            ref conds,
                            consequent: None
                        } if refs.is_empty() && conds.is_empty()
                    );
                    if !is_empty_drs {
                        out_conds.push(next_c);
                    }
                }
                let out_cons = match consequent {
                    Some(c) => Some(Box::new(c.eliminate_equality()?)),
                    None => None,
                };
                Ok(Self::DRS {
                    refs,
                    conds: out_conds,
                    consequent: out_cons,
                })
            }
            Self::Concat { .. } => {
                let simplified = self.simplify()?;
                if matches!(simplified, Self::Concat { .. }) {
                    return Err(sem_err(
                        "cannot eliminate equality on unsimplified DRS concatenation",
                    ));
                }
                simplified.eliminate_equality()
            }
            Self::Proposition { variable, drs } => Ok(Self::Proposition {
                variable: variable.clone(),
                drs: Box::new(drs.eliminate_equality()?),
            }),
            Self::Negated(t) => Ok(Self::Negated(Box::new(t.eliminate_equality()?))),
            Self::Lambda { variable, term } => Ok(Self::Lambda {
                variable: variable.clone(),
                term: Box::new(term.eliminate_equality()?),
            }),
            Self::Application { function, argument } => Ok(Self::Application {
                function: Box::new(function.eliminate_equality()?),
                argument: Box::new(argument.eliminate_equality()?),
            }),
            Self::And { first, second } => Ok(Self::And {
                first: Box::new(first.eliminate_equality()?),
                second: Box::new(second.eliminate_equality()?),
            }),
            Self::Or { first, second } => Ok(Self::Or {
                first: Box::new(first.eliminate_equality()?),
                second: Box::new(second.eliminate_equality()?),
            }),
            Self::Imp { first, second } => Ok(Self::Imp {
                first: Box::new(first.eliminate_equality()?),
                second: Box::new(second.eliminate_equality()?),
            }),
            Self::Iff { first, second } => Ok(Self::Iff {
                first: Box::new(first.eliminate_equality()?),
                second: Box::new(second.eliminate_equality()?),
            }),
            Self::Equality { first, second } => Ok(Self::Equality {
                first: Box::new(first.eliminate_equality()?),
                second: Box::new(second.eliminate_equality()?),
            }),
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_)
            | Self::PossibleAntecedents(_) => Ok(self.clone()),
        }
    }

    /// Render this DRT expression as a multi-line ASCII DRS box diagram.
    pub fn pretty_format(&self) -> String {
        self.pretty_lines().join("\n")
    }

    fn pretty_lines(&self) -> Vec<String> {
        match self {
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_) => {
                let s = self.to_string();
                let blank = " ".repeat(s.len());
                vec![blank.clone(), blank.clone(), s, blank]
            }
            Self::PossibleAntecedents(_) => {
                let s = self.to_string();
                let blank = " ".repeat(s.len());
                vec![blank.clone(), blank, s]
            }
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                let refs_line = order_ref_strings(refs).join(" ");
                let mut cond_lines = Vec::new();
                for cond in conds {
                    for line in cond.pretty_lines() {
                        if !line.trim().is_empty() {
                            cond_lines.push(line);
                        }
                    }
                }
                let mut width = refs_line.len();
                for l in &cond_lines {
                    if l.len() > width {
                        width = l.len();
                    }
                }
                let mut box_lines = Vec::with_capacity(cond_lines.len() + 4);
                box_lines.push(format!(" _{}_ ", "_".repeat(width)));
                box_lines.push(format!("| {:<width$} |", refs_line));
                box_lines.push(format!("|-{}-|", "-".repeat(width)));
                for line in cond_lines {
                    box_lines.push(format!("| {:<width$} |", line));
                }
                box_lines.push(format!("|_{}_|", "_".repeat(width)));
                if let Some(cons) = consequent {
                    assemble_pretty(box_lines, "->", cons.pretty_lines())
                } else {
                    box_lines
                }
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let lhs = pretty_subex_concat(first);
                let rhs = pretty_subex_concat(second);
                let combined = assemble_pretty(lhs, "+", rhs);
                if let Some(cons) = consequent {
                    assemble_pretty(combined, "->", cons.pretty_lines())
                } else {
                    combined
                }
            }
            Self::Or { first, second } => {
                let lhs = pretty_subex_or(first);
                let rhs = pretty_subex_or(second);
                assemble_pretty(lhs, "|", rhs)
            }
            Self::And { first, second } => {
                assemble_pretty(first.pretty_lines(), "&", second.pretty_lines())
            }
            Self::Imp { first, second } => {
                assemble_pretty(first.pretty_lines(), "->", second.pretty_lines())
            }
            Self::Iff { first, second } => {
                assemble_pretty(first.pretty_lines(), "<->", second.pretty_lines())
            }
            Self::Equality { first, second } => {
                assemble_pretty(first.pretty_lines(), "=", second.pretty_lines())
            }
            Self::Negated(term) => {
                let term_lines = term.pretty_lines();
                let mut out = Vec::with_capacity(term_lines.len());
                for (idx, line) in term_lines.into_iter().enumerate() {
                    let prefix = match idx {
                        2 => "__  ",
                        3 => "  | ",
                        _ => "    ",
                    };
                    out.push(format!("{prefix}{line}"));
                }
                out
            }
            Self::Proposition { variable, drs } => {
                let drs_lines = drs.pretty_lines();
                let var_str = variable.to_string();
                let blank = " ".repeat(var_str.len());
                let mut out = Vec::with_capacity(drs_lines.len());
                for (idx, line) in drs_lines.into_iter().enumerate() {
                    if idx == 1 {
                        out.push(format!("{var_str}:{line}"));
                    } else {
                        out.push(format!("{blank} {line}"));
                    }
                }
                out
            }
            Self::Lambda { variable, term } => {
                let mut vars = vec![variable.to_string()];
                let mut cur = term.as_ref();
                while let Self::Lambda {
                    variable: next_v,
                    term: next_t,
                } = cur
                {
                    vars.push(next_v.to_string());
                    cur = next_t.as_ref();
                }
                let var_string = format!("{}.", vars.join(" "));
                let blank = " ".repeat(var_string.len());
                let term_lines = cur.pretty_lines();
                let mut out = Vec::with_capacity(term_lines.len());
                for (idx, line) in term_lines.into_iter().enumerate() {
                    match idx {
                        1 => out.push(format!(" \\  {blank}{line}")),
                        2 => out.push(format!(" /\\ {var_string}{line}")),
                        _ => out.push(format!("    {blank}{line}")),
                    }
                }
                out
            }
            Self::Application { .. } => {
                let (func, args) = self.uncurry();
                let func_lines = func.pretty_lines();
                let arg_lines_vec: Vec<Vec<String>> =
                    args.iter().map(|a| a.pretty_lines()).collect();
                let mut max_lines = func_lines.len();
                for al in &arg_lines_vec {
                    if al.len() > max_lines {
                        max_lines = al.len();
                    }
                }
                let func_padded = pad_vertically(func_lines, max_lines);
                let args_padded: Vec<Vec<String>> = arg_lines_vec
                    .into_iter()
                    .map(|al| pad_vertically(al, max_lines))
                    .collect();
                let mut out = Vec::with_capacity(max_lines);
                for row in 0..max_lines {
                    let fl = &func_padded[row];
                    let row_args: Vec<&str> =
                        args_padded.iter().map(|al| al[row].as_str()).collect();
                    if row == 2 {
                        out.push(format!("{fl}({})", row_args.join(",")));
                    } else {
                        out.push(format!("{fl} {} ", row_args.join(" ")));
                    }
                }
                out
            }
        }
    }

    fn to_canonical<'a>(&'a self, binders: &mut Vec<&'a str>) -> CanonicalDrt<'a> {
        match self {
            Self::IndividualVariable(v) => Self::canon_var(v, DrtVarKind::Individual, binders),
            Self::EventVariable(v) => Self::canon_var(v, DrtVarKind::Event, binders),
            Self::FunctionVariable(v) => Self::canon_var(v, DrtVarKind::Function, binders),
            Self::Constant(v) => Self::canon_var(v, DrtVarKind::Constant, binders),
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                let kinds: Vec<DrtVarKind> = refs.iter().map(DrtVarKind::of).collect();
                for r in refs {
                    binders.push(r.name());
                }
                let c_conds = conds.iter().map(|c| c.to_canonical(binders)).collect();
                let c_cons = consequent
                    .as_ref()
                    .map(|c| Box::new(c.to_canonical(binders)));
                for _ in refs {
                    binders.pop();
                }
                CanonicalDrt::Drs(kinds, c_conds, c_cons)
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => CanonicalDrt::Concat(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
                consequent
                    .as_ref()
                    .map(|c| Box::new(c.to_canonical(binders))),
            ),
            Self::Application { function, argument } => CanonicalDrt::App(
                Box::new(function.to_canonical(binders)),
                Box::new(argument.to_canonical(binders)),
            ),
            Self::Lambda { variable, term } => {
                let kind = DrtVarKind::of(variable);
                binders.push(variable.name());
                let body = term.to_canonical(binders);
                binders.pop();
                CanonicalDrt::Lambda(kind, Box::new(body))
            }
            Self::Negated(t) => CanonicalDrt::Negated(Box::new(t.to_canonical(binders))),
            Self::And { first, second } => CanonicalDrt::And(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Or { first, second } => CanonicalDrt::Or(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Imp { first, second } => CanonicalDrt::Imp(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Iff { first, second } => CanonicalDrt::Iff(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Equality { first, second } => CanonicalDrt::Eq(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Proposition { variable, drs } => CanonicalDrt::Prop(
                Box::new(Self::canon_var(variable, DrtVarKind::of(variable), binders)),
                Box::new(drs.to_canonical(binders)),
            ),
            Self::PossibleAntecedents(vars) => CanonicalDrt::PossibleAntecedents(
                vars.iter()
                    .map(|v| Self::canon_var(v, DrtVarKind::of(v), binders))
                    .collect(),
            ),
        }
    }

    fn canon_var<'a>(var: &'a Variable, kind: DrtVarKind, binders: &[&'a str]) -> CanonicalDrt<'a> {
        for (depth, &bound) in binders.iter().rev().enumerate() {
            if bound == var.name() {
                return CanonicalDrt::Bound(depth, kind);
            }
        }
        CanonicalDrt::Free(var.name(), kind)
    }
}

impl PartialEq for DrtExpression {
    fn eq(&self, other: &Self) -> bool {
        let mut lb = Vec::new();
        let mut rb = Vec::new();
        self.to_canonical(&mut lb) == other.to_canonical(&mut rb)
    }
}

impl Eq for DrtExpression {}

impl PartialOrd for DrtExpression {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DrtExpression {
    fn cmp(&self, other: &Self) -> Ordering {
        let mut lb = Vec::new();
        let mut rb = Vec::new();
        self.to_canonical(&mut lb).cmp(&other.to_canonical(&mut rb))
    }
}

impl Hash for DrtExpression {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut binders = Vec::new();
        self.to_canonical(&mut binders).hash(state);
    }
}

fn pad_vertically(mut lines: Vec<String>, max_lines: usize) -> Vec<String> {
    let width = lines.first().map_or(0, String::len);
    let pad = " ".repeat(width);
    while lines.len() < max_lines {
        lines.push(pad.clone());
    }
    lines
}

fn strip_outer_parens(lines: Vec<String>) -> Vec<String> {
    lines
        .into_iter()
        .map(|l| {
            if l.len() >= 2 {
                l[1..l.len() - 1].to_string()
            } else {
                l
            }
        })
        .collect()
}

fn pretty_subex_concat(subex: &DrtExpression) -> Vec<String> {
    if matches!(
        subex,
        DrtExpression::Concat {
            consequent: None,
            ..
        }
    ) {
        strip_outer_parens(subex.pretty_lines())
    } else {
        subex.pretty_lines()
    }
}

fn pretty_subex_or(subex: &DrtExpression) -> Vec<String> {
    if matches!(subex, DrtExpression::Or { .. }) {
        strip_outer_parens(subex.pretty_lines())
    } else {
        subex.pretty_lines()
    }
}

fn assemble_pretty(first: Vec<String>, op: &str, second: Vec<String>) -> Vec<String> {
    let max_lines = first.len().max(second.len());
    let f_pad = pad_vertically(first, max_lines);
    let s_pad = pad_vertically(second, max_lines);
    let blank = " ".repeat(op.len());
    let mut out = Vec::with_capacity(max_lines);
    for (idx, (fl, sl)) in f_pad.into_iter().zip(s_pad).enumerate() {
        if idx == 2 {
            out.push(format!("({fl} {op} {sl})"));
        } else {
            out.push(format!(" {fl} {blank} {sl} "));
        }
    }
    out
}

fn ref_sort_key_num(suffix: &str) -> i64 {
    if suffix.is_empty() {
        -1
    } else {
        suffix.parse::<i64>().unwrap_or(i64::MAX)
    }
}

fn order_ref_strings(refs: &[Variable]) -> Vec<String> {
    order_ref_vars(refs)
        .into_iter()
        .map(|v| v.name().to_string())
        .collect()
}

fn order_ref_vars(refs: &[Variable]) -> Vec<Variable> {
    let mut other_vars = Vec::new();
    let mut event_vars = Vec::new();
    let mut func_vars = Vec::new();
    let mut ind_vars = Vec::new();

    for r in refs {
        if r.is_indvar() {
            ind_vars.push(r.clone());
        } else if r.is_funcvar() {
            func_vars.push(r.clone());
        } else if r.is_eventvar() {
            event_vars.push(r.clone());
        } else {
            other_vars.push(r.clone());
        }
    }

    other_vars.sort_by(|a, b| a.name().cmp(b.name()));
    event_vars.sort_by(|a, b| {
        let sa = a.name().get(2..).unwrap_or("");
        let sb = b.name().get(2..).unwrap_or("");
        ref_sort_key_num(sa).cmp(&ref_sort_key_num(sb))
    });
    func_vars.sort_by(|a, b| {
        let ca = a.name().chars().next().unwrap_or('\0');
        let cb = b.name().chars().next().unwrap_or('\0');
        let sa = a.name().get(1..).unwrap_or("");
        let sb = b.name().get(1..).unwrap_or("");
        (ca, ref_sort_key_num(sa)).cmp(&(cb, ref_sort_key_num(sb)))
    });
    ind_vars.sort_by(|a, b| {
        let ca = a.name().chars().next().unwrap_or('\0');
        let cb = b.name().chars().next().unwrap_or('\0');
        let sa = a.name().get(1..).unwrap_or("");
        let sb = b.name().get(1..).unwrap_or("");
        (ca, ref_sort_key_num(sa)).cmp(&(cb, ref_sort_key_num(sb)))
    });

    let mut out = Vec::with_capacity(refs.len());
    out.extend(other_vars);
    out.extend(event_vars);
    out.extend(func_vars);
    out.extend(ind_vars);
    out
}

impl fmt::Display for DrtExpression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndividualVariable(v)
            | Self::EventVariable(v)
            | Self::FunctionVariable(v)
            | Self::Constant(v) => write!(f, "{v}"),
            Self::PossibleAntecedents(vars) => {
                let s: Vec<&str> = vars.iter().map(Variable::name).collect();
                write!(f, "[{}]", s.join(","))
            }
            Self::DRS {
                refs,
                conds,
                consequent,
            } => {
                let refs_str = order_ref_strings(refs).join(",");
                let conds_str = conds
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let drs = format!("([{refs_str}],[{conds_str}])");
                if let Some(cons) = consequent {
                    write!(f, "({drs} -> {cons})")
                } else {
                    f.write_str(&drs)
                }
            }
            Self::Concat {
                first,
                second,
                consequent,
            } => {
                let f_str = format_concat_subex(first);
                let s_str = format_concat_subex(second);
                let combined = format!("({f_str} + {s_str})");
                if let Some(cons) = consequent {
                    write!(f, "({combined} -> {cons})")
                } else {
                    f.write_str(&combined)
                }
            }
            Self::Proposition { variable, drs } => write!(f, "prop({variable}, {drs})"),
            Self::Negated(term) => write!(f, "-{term}"),
            Self::And { first, second } => write!(f, "({first} & {second})"),
            Self::Or { first, second } => write!(f, "({first} | {second})"),
            Self::Imp { first, second } => write!(f, "({first} -> {second})"),
            Self::Iff { first, second } => write!(f, "({first} <-> {second})"),
            Self::Equality { first, second } => write!(f, "({first} = {second})"),
            Self::Lambda { variable, term } => {
                let mut vars = vec![variable.name()];
                let mut cur = term.as_ref();
                while let Self::Lambda {
                    variable: v,
                    term: t,
                } = cur
                {
                    vars.push(v.name());
                    cur = t.as_ref();
                }
                write!(f, "\\{}.{cur}", vars.join(" "))
            }
            Self::Application { function, argument } => {
                let (base, args) = self.uncurry();
                if base.is_variable_expr() {
                    let arg_strs: Vec<String> = args.iter().map(ToString::to_string).collect();
                    write!(f, "{base}({})", arg_strs.join(","))
                } else {
                    let paren_func = matches!(function.as_ref(), Self::Lambda { .. });
                    if paren_func {
                        write!(f, "({function})({argument})")
                    } else {
                        write!(f, "{function}({argument})")
                    }
                }
            }
        }
    }
}

fn format_concat_subex(subex: &DrtExpression) -> String {
    let s = subex.to_string();
    if matches!(
        subex,
        DrtExpression::Concat {
            consequent: None,
            ..
        }
    ) && s.len() >= 2
    {
        s[1..s.len() - 1].to_string()
    } else {
        s
    }
}

struct AnaphoraBudget {
    remaining: usize,
    limit: usize,
}

impl AnaphoraBudget {
    fn new(limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(NltkError::invalid_argument(
                "max_anaphora_operations",
                "must be at least 1",
            ));
        }
        Ok(Self {
            remaining: limit,
            limit,
        })
    }

    fn spend(&mut self) -> Result<()> {
        if self.remaining == 0 {
            return Err(sem_err(format!(
                "refusing to resolve anaphora: candidate examinations exceeded max_anaphora_operations ({})",
                self.limit
            )));
        }
        self.remaining -= 1;
        Ok(())
    }
}

/// Resolve `PRO(x)` anaphoric expressions within `expr` using default [`SemanticsLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn resolve_anaphora(expr: &DrtExpression) -> Result<DrtExpression> {
    resolve_anaphora_with_limits(expr, &SemanticsLimits::default())
}

/// Resolve `PRO(x)` anaphoric expressions within `expr` enforcing `limits.max_anaphora_operations()`
/// (CVE-2026-12873 / CWE-770).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn resolve_anaphora_with_limits(
    expr: &DrtExpression,
    limits: &SemanticsLimits,
) -> Result<DrtExpression> {
    limits.validate()?;
    let mut budget = AnaphoraBudget::new(limits.max_anaphora_operations())?;
    let mut trail = Vec::new();
    resolve_anaphora_inner(expr, &mut trail, &mut budget)
}

fn resolve_anaphora_inner<'a>(
    expr: &'a DrtExpression,
    trail: &mut Vec<&'a DrtExpression>,
    budget: &mut AnaphoraBudget,
) -> Result<DrtExpression> {
    match expr {
        DrtExpression::Application { function, argument } => {
            if expr.is_pronoun_function() {
                let Some(arg_var) = argument.as_variable() else {
                    return Err(sem_err("pronoun PRO argument must be a variable"));
                };
                let arg_kind = DrtVarKind::of(arg_var);
                let mut candidates = Vec::new();
                for ancestor in trail.iter() {
                    for r in ancestor.get_refs(false) {
                        budget.spend()?;
                        if DrtVarKind::of(&r) == arg_kind && &r != arg_var {
                            candidates.push(r);
                        }
                    }
                }
                let rhs = if candidates.len() == 1 {
                    // INVARIANT: `candidates.len() == 1` verified immediately above.
                    DrtExpression::from_variable(candidates.into_iter().next().expect("single"))
                } else {
                    DrtExpression::PossibleAntecedents(candidates)
                };
                Ok(DrtExpression::Equality {
                    first: argument.clone(),
                    second: Box::new(rhs),
                })
            } else {
                trail.push(expr);
                let r_func = resolve_anaphora_inner(function, trail, budget)?;
                let r_arg = resolve_anaphora_inner(argument, trail, budget)?;
                trail.pop();
                Ok(DrtExpression::Application {
                    function: Box::new(r_func),
                    argument: Box::new(r_arg),
                })
            }
        }
        DrtExpression::DRS {
            refs,
            conds,
            consequent,
        } => {
            trail.push(expr);
            let mut r_conds = Vec::with_capacity(conds.len());
            for cond in conds {
                let mut r_cond = resolve_anaphora_inner(cond, trail, budget)?;
                if let DrtExpression::Equality { first, second } = &mut r_cond {
                    if matches!(first.as_ref(), DrtExpression::PossibleAntecedents(_)) {
                        std::mem::swap(first, second);
                    }
                    if let DrtExpression::PossibleAntecedents(cands) = second.as_ref()
                        && cands.is_empty()
                    {
                        trail.pop();
                        return Err(sem_err(format!(
                            "variable '{}' does not resolve to anything",
                            first
                        )));
                    }
                }
                r_conds.push(r_cond);
            }
            let r_cons = match consequent {
                Some(c) => Some(Box::new(resolve_anaphora_inner(c, trail, budget)?)),
                None => None,
            };
            trail.pop();
            Ok(DrtExpression::DRS {
                refs: refs.clone(),
                conds: r_conds,
                consequent: r_cons,
            })
        }
        DrtExpression::Concat {
            first,
            second,
            consequent,
        } => {
            trail.push(expr);
            let r_first = resolve_anaphora_inner(first, trail, budget)?;
            let r_second = resolve_anaphora_inner(second, trail, budget)?;
            let r_cons = match consequent {
                Some(c) => Some(Box::new(resolve_anaphora_inner(c, trail, budget)?)),
                None => None,
            };
            trail.pop();
            Ok(DrtExpression::Concat {
                first: Box::new(r_first),
                second: Box::new(r_second),
                consequent: r_cons,
            })
        }
        DrtExpression::Negated(term) => {
            trail.push(expr);
            let inner = resolve_anaphora_inner(term, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Negated(Box::new(inner)))
        }
        DrtExpression::And { first, second } => {
            trail.push(expr);
            let a = resolve_anaphora_inner(first, trail, budget)?;
            let b = resolve_anaphora_inner(second, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::And {
                first: Box::new(a),
                second: Box::new(b),
            })
        }
        DrtExpression::Or { first, second } => {
            trail.push(expr);
            let a = resolve_anaphora_inner(first, trail, budget)?;
            let b = resolve_anaphora_inner(second, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Or {
                first: Box::new(a),
                second: Box::new(b),
            })
        }
        DrtExpression::Imp { first, second } => {
            trail.push(expr);
            let a = resolve_anaphora_inner(first, trail, budget)?;
            let b = resolve_anaphora_inner(second, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Imp {
                first: Box::new(a),
                second: Box::new(b),
            })
        }
        DrtExpression::Iff { first, second } => {
            trail.push(expr);
            let a = resolve_anaphora_inner(first, trail, budget)?;
            let b = resolve_anaphora_inner(second, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Iff {
                first: Box::new(a),
                second: Box::new(b),
            })
        }
        DrtExpression::Equality { first, second } => {
            trail.push(expr);
            let a = resolve_anaphora_inner(first, trail, budget)?;
            let b = resolve_anaphora_inner(second, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Equality {
                first: Box::new(a),
                second: Box::new(b),
            })
        }
        DrtExpression::Lambda { variable, term } => {
            trail.push(expr);
            let t = resolve_anaphora_inner(term, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Lambda {
                variable: variable.clone(),
                term: Box::new(t),
            })
        }
        DrtExpression::Proposition { variable, drs } => {
            trail.push(expr);
            let d = resolve_anaphora_inner(drs, trail, budget)?;
            trail.pop();
            Ok(DrtExpression::Proposition {
                variable: variable.clone(),
                drs: Box::new(d),
            })
        }
        DrtExpression::IndividualVariable(_)
        | DrtExpression::EventVariable(_)
        | DrtExpression::FunctionVariable(_)
        | DrtExpression::Constant(_)
        | DrtExpression::PossibleAntecedents(_) => Ok(expr.clone()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DrtTok {
    Drs,
    Lambda,
    Not,
    And,
    Or,
    Imp,
    Iff,
    Eq,
    Neq,
    Plus,
    Colon,
    Dot,
    Open,
    Close,
    OpenBracket,
    CloseBracket,
    Comma,
    Ident(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrtPrec {
    Lambda,
    Not,
    App,
    Eq,
    Colon,
    Plus,
    And,
    Or,
    Imp,
    Iff,
    Top,
}

impl DrtPrec {
    fn level(self) -> u8 {
        match self {
            Self::Lambda => 1,
            Self::Not => 2,
            Self::App => 3,
            Self::Eq => 4,
            Self::Colon => 5,
            Self::Plus => 6,
            Self::And => 7,
            Self::Or => 8,
            Self::Imp => 9,
            Self::Iff => 10,
            Self::Top => 11,
        }
    }

    fn has_priority(op: Self, ctx: Self) -> bool {
        op.level() < ctx.level() || (op == Self::App && op.level() == ctx.level())
    }
}

/// Recursive-descent parser for DRT expressions (`DRS([x],[cond])`, `([x],[cond])`, `+`, `->`,
/// `|`, `:`, `\`, `=`, `!=`, `PRO(x)`).
#[derive(Debug, Clone, Default)]
pub struct DrtParser {
    limits: SemanticsLimits,
}

impl DrtParser {
    /// Create a [`DrtParser`] with default [`SemanticsLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`DrtParser`] enforcing explicit [`SemanticsLimits`].
    pub fn with_limits(limits: SemanticsLimits) -> Self {
        Self { limits }
    }

    /// Parse `input` into a [`DrtExpression`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse(&self, input: &str) -> Result<DrtExpression> {
        self.limits.validate()?;
        let tokens = tokenize_drt(input)?;
        if tokens.is_empty() {
            return Err(sem_err("empty DRT expression"));
        }
        let mut state = DrtParserState {
            tokens,
            pos: 0,
            depth: 0,
            max_depth: self.limits.max_drs_depth(),
        };
        let expr = state.parse_expr(DrtPrec::Top)?;
        if state.pos < state.tokens.len() {
            return Err(sem_err(format!(
                "unexpected trailing token in DRT expression at index {}",
                state.pos
            )));
        }
        Ok(expr)
    }
}

fn tokenize_drt(input: &str) -> Result<Vec<DrtTok>> {
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if input[i..].starts_with("<->") || input[i..].starts_with("<=>") {
            tokens.push(DrtTok::Iff);
            i += 3;
            continue;
        }
        if input[i..].starts_with("->") || input[i..].starts_with("=>") {
            tokens.push(DrtTok::Imp);
            i += 2;
            continue;
        }
        if input[i..].starts_with("!=") {
            tokens.push(DrtTok::Neq);
            i += 2;
            continue;
        }
        if input[i..].starts_with("==") {
            tokens.push(DrtTok::Eq);
            i += 2;
            continue;
        }
        let single = match b {
            b'\\' => Some(DrtTok::Lambda),
            b'-' | b'!' => Some(DrtTok::Not),
            b'&' | b'^' => Some(DrtTok::And),
            b'|' => Some(DrtTok::Or),
            b'=' => Some(DrtTok::Eq),
            b'+' => Some(DrtTok::Plus),
            b':' => Some(DrtTok::Colon),
            b'.' => Some(DrtTok::Dot),
            b'(' => Some(DrtTok::Open),
            b')' => Some(DrtTok::Close),
            b'[' => Some(DrtTok::OpenBracket),
            b']' => Some(DrtTok::CloseBracket),
            b',' => Some(DrtTok::Comma),
            _ => None,
        };
        if let Some(tok) = single {
            tokens.push(tok);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace()
                || matches!(
                    c,
                    b'\\'
                        | b'-'
                        | b'!'
                        | b'&'
                        | b'^'
                        | b'|'
                        | b'='
                        | b'+'
                        | b':'
                        | b'.'
                        | b'('
                        | b')'
                        | b'['
                        | b']'
                        | b','
                )
                || input[i..].starts_with("<->")
                || input[i..].starts_with("<=>")
                || input[i..].starts_with("->")
                || input[i..].starts_with("=>")
            {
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
                "unexpected character at byte offset {start} in DRT expression"
            )));
        }
        let word = &input[start..i];
        let tok = match word {
            "not" => DrtTok::Not,
            "and" => DrtTok::And,
            "or" => DrtTok::Or,
            "implies" => DrtTok::Imp,
            "iff" => DrtTok::Iff,
            w if w.eq_ignore_ascii_case("DRS") => DrtTok::Drs,
            _ => DrtTok::Ident(word.to_string()),
        };
        tokens.push(tok);
    }
    Ok(tokens)
}

struct DrtParserState {
    tokens: Vec<DrtTok>,
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl DrtParserState {
    fn peek(&self) -> Option<&DrtTok> {
        self.tokens.get(self.pos)
    }

    fn next_tok(&mut self) -> Result<DrtTok> {
        if let Some(tok) = self.tokens.get(self.pos).cloned() {
            self.pos += 1;
            Ok(tok)
        } else {
            Err(sem_err("unexpected end of DRT expression"))
        }
    }

    fn expect_tok(&mut self, expected: DrtTok) -> Result<()> {
        let tok = self.next_tok()?;
        if tok == expected {
            Ok(())
        } else {
            Err(sem_err(format!(
                "expected {expected:?} in DRT expression, found {tok:?}"
            )))
        }
    }

    fn parse_expr(&mut self, ctx: DrtPrec) -> Result<DrtExpression> {
        self.depth += 1;
        if self.depth > self.max_depth {
            self.depth -= 1;
            return Err(sem_err(format!(
                "DRT expression exceeds maximum nesting depth ({})",
                self.max_depth
            )));
        }
        let res = self.parse_expr_inner(ctx);
        self.depth -= 1;
        res
    }

    fn parse_expr_inner(&mut self, ctx: DrtPrec) -> Result<DrtExpression> {
        let tok = self.next_tok()?;
        let accum = match tok {
            DrtTok::Not => {
                let inner = self.parse_expr(DrtPrec::Not)?;
                DrtExpression::Negated(Box::new(inner))
            }
            DrtTok::Lambda => self.parse_lambda()?,
            DrtTok::Drs => {
                self.expect_tok(DrtTok::Open)?;
                self.parse_drs()?
            }
            DrtTok::Open => {
                if matches!(self.peek(), Some(DrtTok::OpenBracket)) {
                    self.parse_drs()?
                } else {
                    let inner = self.parse_expr(DrtPrec::Top)?;
                    self.expect_tok(DrtTok::Close)?;
                    inner
                }
            }
            DrtTok::Ident(name) => {
                if matches!(self.peek(), Some(DrtTok::Colon)) {
                    self.pos += 1;
                    let var = Variable::new(name)?;
                    let drs = self.parse_expr(DrtPrec::Colon)?;
                    DrtExpression::Proposition {
                        variable: var,
                        drs: Box::new(drs),
                    }
                } else {
                    self.parse_variable_or_call(name)?
                }
            }
            other => {
                return Err(sem_err(format!(
                    "unexpected token {other:?} in DRT expression"
                )));
            }
        };
        self.parse_adjuncts(accum, ctx)
    }

    fn parse_variable_or_call(&mut self, name: String) -> Result<DrtExpression> {
        let var = Variable::new(name)?;
        let mut accum = DrtExpression::from_variable(var);
        if matches!(self.peek(), Some(DrtTok::Open)) {
            if matches!(
                accum,
                DrtExpression::IndividualVariable(_) | DrtExpression::EventVariable(_)
            ) {
                return Err(sem_err(format!(
                    "variable '{accum}' may not be applied as a predicate in DRT"
                )));
            }
            self.pos += 1;
            accum = self.parse_curried_args(accum)?;
        }
        Ok(accum)
    }

    fn parse_curried_args(&mut self, mut func: DrtExpression) -> Result<DrtExpression> {
        let first_arg = self.parse_expr(DrtPrec::App)?;
        func = DrtExpression::apply(func, first_arg);
        while matches!(self.peek(), Some(DrtTok::Comma)) {
            self.pos += 1;
            let next_arg = self.parse_expr(DrtPrec::App)?;
            func = DrtExpression::apply(func, next_arg);
        }
        self.expect_tok(DrtTok::Close)?;
        Ok(func)
    }

    fn parse_lambda(&mut self) -> Result<DrtExpression> {
        let mut vars = vec![self.next_ident_var("abstracted")?];
        while matches!(self.peek(), Some(DrtTok::Ident(_))) {
            vars.push(self.next_ident_var("abstracted")?);
            if self.depth + vars.len() > self.max_depth {
                return Err(sem_err(format!(
                    "DRT expression exceeds maximum nesting depth ({})",
                    self.max_depth
                )));
            }
        }
        if matches!(self.peek(), Some(DrtTok::Dot)) {
            self.pos += 1;
        }
        let mut body = self.parse_expr(DrtPrec::Lambda)?;
        while let Some(v) = vars.pop() {
            body = DrtExpression::Lambda {
                variable: v,
                term: Box::new(body),
            };
        }
        Ok(body)
    }

    fn next_ident_var(&mut self, role: &str) -> Result<Variable> {
        let tok = self.next_tok()?;
        let DrtTok::Ident(name) = tok else {
            return Err(sem_err(format!(
                "expected variable to be {role} in DRT, found {tok:?}"
            )));
        };
        let var = Variable::new(name)?;
        if var.is_constant() {
            return Err(sem_err(format!("constant '{var}' cannot be {role} in DRT")));
        }
        Ok(var)
    }

    fn parse_drs(&mut self) -> Result<DrtExpression> {
        self.expect_tok(DrtTok::OpenBracket)?;
        let mut refs = Vec::new();
        while !matches!(self.peek(), Some(DrtTok::CloseBracket) | None) {
            if !refs.is_empty() && matches!(self.peek(), Some(DrtTok::Comma)) {
                self.pos += 1;
            }
            refs.push(self.next_ident_var("quantified")?);
        }
        self.expect_tok(DrtTok::CloseBracket)?;

        if matches!(self.peek(), Some(DrtTok::Comma)) {
            self.pos += 1;
        }

        self.expect_tok(DrtTok::OpenBracket)?;
        let mut conds = Vec::new();
        while !matches!(self.peek(), Some(DrtTok::CloseBracket) | None) {
            if !conds.is_empty() && matches!(self.peek(), Some(DrtTok::Comma)) {
                self.pos += 1;
            }
            conds.push(self.parse_expr(DrtPrec::Top)?);
        }
        self.expect_tok(DrtTok::CloseBracket)?;
        self.expect_tok(DrtTok::Close)?;

        Ok(DrtExpression::DRS {
            refs,
            conds,
            consequent: None,
        })
    }

    fn parse_adjuncts(&mut self, mut expr: DrtExpression, ctx: DrtPrec) -> Result<DrtExpression> {
        let mut chain = 0usize;
        loop {
            let start_pos = self.pos;

            if DrtPrec::has_priority(DrtPrec::App, ctx) && matches!(self.peek(), Some(DrtTok::Open))
            {
                if !matches!(
                    expr,
                    DrtExpression::Lambda { .. }
                        | DrtExpression::Application { .. }
                        | DrtExpression::FunctionVariable(_)
                        | DrtExpression::Constant(_)
                ) {
                    return Err(sem_err(format!(
                        "DRT expression '{expr}' cannot take arguments"
                    )));
                }
                chain += 1;
                if self.depth + chain > self.max_depth {
                    return Err(sem_err(format!(
                        "DRT expression exceeds maximum nesting depth ({})",
                        self.max_depth
                    )));
                }
                self.pos += 1;
                expr = self.parse_curried_args(expr)?;
            }

            if let Some(tok @ (DrtTok::Eq | DrtTok::Neq)) = self.peek().cloned()
                && DrtPrec::has_priority(DrtPrec::Eq, ctx)
            {
                chain += 1;
                if self.depth + chain > self.max_depth {
                    return Err(sem_err(format!(
                        "DRT expression exceeds maximum nesting depth ({})",
                        self.max_depth
                    )));
                }
                self.pos += 1;
                let rhs = self.parse_expr(DrtPrec::Eq)?;
                expr = DrtExpression::Equality {
                    first: Box::new(expr),
                    second: Box::new(rhs),
                };
                if tok == DrtTok::Neq {
                    expr = DrtExpression::Negated(Box::new(expr));
                }
            }

            while let Some(tok) = self.peek().cloned() {
                let op_prec = match tok {
                    DrtTok::Plus => Some(DrtPrec::Plus),
                    DrtTok::And => Some(DrtPrec::And),
                    DrtTok::Or => Some(DrtPrec::Or),
                    DrtTok::Imp => Some(DrtPrec::Imp),
                    DrtTok::Iff => Some(DrtPrec::Iff),
                    _ => None,
                };
                let Some(op_prec) = op_prec else {
                    break;
                };
                if !DrtPrec::has_priority(op_prec, ctx) {
                    break;
                }
                chain += 1;
                if self.depth + chain > self.max_depth {
                    return Err(sem_err(format!(
                        "DRT expression exceeds maximum nesting depth ({})",
                        self.max_depth
                    )));
                }
                self.pos += 1;
                let rhs = self.parse_expr(op_prec)?;
                expr = match tok {
                    DrtTok::Plus => DrtExpression::Concat {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                        consequent: None,
                    },
                    DrtTok::And => DrtExpression::And {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    DrtTok::Or => DrtExpression::Or {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    DrtTok::Imp => match expr {
                        DrtExpression::DRS {
                            refs,
                            conds,
                            consequent: None,
                        } => DrtExpression::DRS {
                            refs,
                            conds,
                            consequent: Some(Box::new(rhs)),
                        },
                        DrtExpression::Concat {
                            first,
                            second,
                            consequent: None,
                        } => DrtExpression::Concat {
                            first,
                            second,
                            consequent: Some(Box::new(rhs)),
                        },
                        other => {
                            return Err(sem_err(format!(
                                "antecedent of DRT implication must be a DRS, found '{other}'"
                            )));
                        }
                    },
                    DrtTok::Iff => DrtExpression::Iff {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    _ => break,
                };
            }

            if self.pos == start_pos {
                break;
            }
        }
        Ok(expr)
    }
}
