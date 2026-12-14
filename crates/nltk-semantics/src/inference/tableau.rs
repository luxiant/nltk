//! Pure safe Rust first-order semantic tableau theorem prover (`TableauProver`,
//! `Categories`, `Agenda`, and per-call local `Context`).

use std::collections::BTreeSet;

use nltk_resf_core::logic::{Expression, Variable, unique_variable};
use nltk_resf_infra::{NltkError, Result};

use crate::inference::api::{ProofResult, Prover};
use crate::limits::SemanticsLimits;
use crate::sem::skolemize::collect_all_vars;

// DD:DQ-139 — Enforce SemanticsLimits and eliminate global mutable counters via local Context.
// DD:DQ-146 — Implement deterministic TableauProver, Categories, Agenda, and Context.

fn inf_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("inference", msg)
}

/// Priority categories governing tableau expansion order in [`Agenda`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Categories {
    /// Positive atomic formula `P(a, ...)`.
    Atom = 0,
    /// Positive propositional variable `P`.
    Prop = 1,
    /// Negated atomic formula `-P(a, ...)`.
    NAtom = 2,
    /// Negated propositional variable `-P`.
    NProp = 3,
    /// Higher-order application with non-atomic argument.
    App = 4,
    /// Negated higher-order application.
    NApp = 5,
    /// Negated equality `-(a = b)`.
    NEq = 6,
    /// Double negation `--A`.
    DNeg = 7,
    /// Negated universal `-all x.A`.
    NAll = 8,
    /// Negated existential `-exists x.A`.
    NExists = 9,
    /// Conjunction `A & B`.
    And = 10,
    /// Negated disjunction `-(A | B)`.
    NOr = 11,
    /// Negated implication `-(A -> B)`.
    NImp = 12,
    /// Disjunction `A | B` (branching).
    Or = 13,
    /// Implication `A -> B` (branching).
    Imp = 14,
    /// Negated conjunction `-(A & B)` (branching).
    NAnd = 15,
    /// Biconditional `A <-> B` (branching).
    Iff = 16,
    /// Negated biconditional `-(A <-> B)` (branching).
    NIff = 17,
    /// Equality `a = b`.
    Eq = 18,
    /// Existential `exists x.A` (delta rule).
    Exists = 19,
    /// Universal `all x.A` (gamma rule).
    All = 20,
}

impl Categories {
    const ALL_ORDERED: [Self; 21] = [
        Self::Atom,
        Self::Prop,
        Self::NAtom,
        Self::NProp,
        Self::App,
        Self::NApp,
        Self::NEq,
        Self::DNeg,
        Self::NAll,
        Self::NExists,
        Self::And,
        Self::NOr,
        Self::NImp,
        Self::Or,
        Self::Imp,
        Self::NAnd,
        Self::Iff,
        Self::NIff,
        Self::Eq,
        Self::Exists,
        Self::All,
    ];

    fn index(self) -> usize {
        self as usize
    }
}

/// Entry stored inside a tableau [`Agenda`] bucket.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AgendaItem {
    expr: Expression,
    lambda_ctx: Option<Expression>,
    used_vars: BTreeSet<Expression>,
    exhausted: bool,
}

impl AgendaItem {
    fn new(expr: Expression, lambda_ctx: Option<Expression>) -> Self {
        Self {
            expr,
            lambda_ctx,
            used_vars: BTreeSet::new(),
            exhausted: false,
        }
    }
}

/// Per-call local state eliminating process-global mutable counters in [`TableauProver`].
#[derive(Debug, Clone)]
pub struct Context {
    used_vars: BTreeSet<Variable>,
    steps: usize,
    lambda_counter: usize,
    trace_lines: Vec<String>,
    limits: SemanticsLimits,
}

impl Context {
    /// Initialize a per-call [`Context`] seeded with all identifiers appearing in the proof problem.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn new(limits: SemanticsLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            used_vars: BTreeSet::new(),
            steps: 0,
            lambda_counter: 0,
            trace_lines: Vec::new(),
            limits,
        })
    }

    fn seed_from(&mut self, expr: &Expression) {
        collect_all_vars(expr, &mut self.used_vars);
    }

    fn fresh_indvar(&mut self, pattern: Option<&Variable>) -> Result<Expression> {
        let var = unique_variable(pattern, &self.used_vars)?;
        self.used_vars.insert(var.clone());
        Ok(Expression::from_variable(var))
    }

    fn fresh_context_var(&mut self) -> Result<Variable> {
        loop {
            self.lambda_counter += 1;
            let candidate = Variable::new(format!("X{}", self.lambda_counter))?;
            if self.used_vars.insert(candidate.clone()) {
                return Ok(candidate);
            }
        }
    }

    fn record_step(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > self.limits.max_prover_steps() {
            return Err(inf_err(format!(
                "tableau proof exceeded max_prover_steps ({})",
                self.limits.max_prover_steps()
            )));
        }
        Ok(())
    }

    fn trace_line(&mut self, depth: usize, msg: String) {
        let indent = "   ".repeat(depth);
        self.trace_lines.push(format!("{indent}{msg}"));
    }
}

/// Deterministic prioritized tableau agenda partitioned across the 21 [`Categories`].
#[derive(Debug, Clone)]
pub struct Agenda {
    buckets: Vec<BTreeSet<AgendaItem>>,
}

impl Default for Agenda {
    fn default() -> Self {
        Self::new()
    }
}

impl Agenda {
    /// Create an empty [`Agenda`].
    pub fn new() -> Self {
        Self {
            buckets: vec![BTreeSet::new(); Categories::ALL_ORDERED.len()],
        }
    }

    /// Return the total number of entries across all categories.
    pub fn len(&self) -> usize {
        self.buckets.iter().map(BTreeSet::len).sum()
    }

    /// Return `true` if all buckets are empty.
    pub fn is_empty(&self) -> bool {
        self.buckets.iter().all(BTreeSet::is_empty)
    }

    /// Insert `expr` with optional higher-order `lambda_ctx` into its priority category.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn put(
        &mut self,
        expr: Expression,
        lambda_ctx: Option<Expression>,
        max_size: usize,
    ) -> Result<()> {
        let cat = categorize(&expr)?;
        let item = AgendaItem::new(expr, lambda_ctx);
        let cur_len = self.len();
        let bucket = &mut self.buckets[cat.index()];
        if !bucket.contains(&item) && cur_len >= max_size {
            return Err(inf_err(format!(
                "tableau agenda exceeded max_agenda_size ({max_size})"
            )));
        }
        bucket.insert(item);
        Ok(())
    }

    /// Insert a slice of expressions into the agenda.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn put_all(&mut self, exprs: &[Expression], max_size: usize) -> Result<()> {
        for expr in exprs {
            self.put(expr.clone(), None, max_size)?;
        }
        Ok(())
    }

    fn put_item(&mut self, cat: Categories, item: AgendaItem, max_size: usize) -> Result<()> {
        let cur_len = self.len();
        let bucket = &mut self.buckets[cat.index()];
        if !bucket.contains(&item) && cur_len >= max_size {
            return Err(inf_err(format!(
                "tableau agenda exceeded max_agenda_size ({max_size})"
            )));
        }
        bucket.insert(item);
        Ok(())
    }

    fn put_atoms(&mut self, atoms: &BTreeSet<(Expression, bool)>, max_size: usize) -> Result<()> {
        for (atom, neg) in atoms {
            if *neg {
                self.put_item(
                    Categories::NAtom,
                    AgendaItem::new(Expression::Negated(Box::new(atom.clone())), None),
                    max_size,
                )?;
            } else {
                self.put_item(
                    Categories::Atom,
                    AgendaItem::new(atom.clone(), None),
                    max_size,
                )?;
            }
        }
        Ok(())
    }

    fn pop_first(&mut self) -> Option<(AgendaItem, Categories)> {
        for cat in Categories::ALL_ORDERED {
            let bucket = &mut self.buckets[cat.index()];
            if bucket.is_empty() {
                continue;
            }
            if matches!(cat, Categories::NEq | Categories::All) {
                let candidate = bucket.iter().find(|it| !it.exhausted).cloned();
                if let Some(item) = candidate {
                    bucket.remove(&item);
                    return Some((item, cat));
                }
            } else if let Some(item) = bucket.pop_first() {
                return Some((item, cat));
            }
        }
        None
    }

    fn replace_all(
        &mut self,
        old_expr: &Expression,
        new_expr: &Expression,
        max_size: usize,
    ) -> Result<()> {
        let Some(old_var) = old_expr.as_variable() else {
            return Ok(());
        };
        let old_buckets = std::mem::replace(
            &mut self.buckets,
            vec![BTreeSet::new(); Categories::ALL_ORDERED.len()],
        );
        for bucket in old_buckets {
            for item in bucket {
                let next_expr = item.expr.replace(old_var, new_expr, false, true)?;
                let next_ctx = match item.lambda_ctx {
                    Some(ctx) => Some(ctx.replace(old_var, new_expr, false, true)?),
                    None => None,
                };
                let mut next_used = BTreeSet::new();
                for u in item.used_vars {
                    next_used.insert(u.replace(old_var, new_expr, false, true)?);
                }
                let cat = categorize(&next_expr)?;
                let next_item = AgendaItem {
                    expr: next_expr,
                    lambda_ctx: next_ctx,
                    used_vars: next_used,
                    exhausted: item.exhausted,
                };
                self.put_item(cat, next_item, max_size)?;
            }
        }
        Ok(())
    }

    fn mark_alls_fresh(&mut self) {
        let bucket = &mut self.buckets[Categories::All.index()];
        let updated: BTreeSet<AgendaItem> = bucket
            .iter()
            .cloned()
            .map(|mut item| {
                item.exhausted = false;
                item
            })
            .collect();
        *bucket = updated;
    }

    fn mark_neqs_fresh(&mut self) {
        let bucket = &mut self.buckets[Categories::NEq.index()];
        let updated: BTreeSet<AgendaItem> = bucket
            .iter()
            .cloned()
            .map(|mut item| {
                item.exhausted = false;
                item
            })
            .collect();
        *bucket = updated;
    }
}

/// Pure safe Rust first-order tableau theorem prover enforcing [`SemanticsLimits`].
#[derive(Debug, Clone, Default)]
pub struct TableauProver {
    limits: SemanticsLimits,
}

impl TableauProver {
    /// Create a [`TableauProver`] with default [`SemanticsLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`TableauProver`] with explicit [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(limits: SemanticsLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self { limits })
    }

    /// Borrow the configured [`SemanticsLimits`].
    pub fn limits(&self) -> &SemanticsLimits {
        &self.limits
    }

    /// Return `true` if `expr` is a first-order tableau atom (predicate/variable/lambda with
    /// recursively atomic arguments).
    pub fn is_atom(expr: &Expression) -> bool {
        let inner = match expr {
            Expression::Negated(t) => t.as_ref(),
            other => other,
        };
        match inner {
            Expression::Application { .. } => {
                let (_func, args) = inner.uncurry();
                args.into_iter().all(Self::is_atom)
            }
            Expression::IndividualVariable(_)
            | Expression::EventVariable(_)
            | Expression::FunctionVariable(_)
            | Expression::Constant(_)
            | Expression::Lambda { .. } => true,
            _ => false,
        }
    }

    fn attempt_proof(&self, initial_agenda: Agenda, ctx: &mut Context) -> Result<bool> {
        struct Branch {
            agenda: Agenda,
            accessible_vars: BTreeSet<Expression>,
            atoms: BTreeSet<(Expression, bool)>,
            depth: usize,
        }

        let max_depth = self.limits.max_prover_depth();
        let max_agenda = self.limits.max_agenda_size();
        let mut branches = vec![Branch {
            agenda: initial_agenda,
            accessible_vars: BTreeSet::new(),
            atoms: BTreeSet::new(),
            depth: 0,
        }];

        while let Some(mut branch) = branches.pop() {
            loop {
                if branch.depth > max_depth {
                    ctx.trace_line(branch.depth, "MAX DEPTH REACHED".to_string());
                    return Err(inf_err(format!(
                        "tableau proof exceeded max_prover_depth ({max_depth})"
                    )));
                }
                ctx.record_step()?;

                let Some((item, category)) = branch.agenda.pop_first() else {
                    ctx.trace_line(branch.depth, "AGENDA EMPTY".to_string());
                    return Ok(false);
                };

                let trace_entry = match &item.lambda_ctx {
                    Some(lctx) => format!("{}, {lctx}", item.expr),
                    None => item.expr.to_string(),
                };
                ctx.trace_line(branch.depth, trace_entry);

                let current = item.expr;
                let lambda_ctx = item.lambda_ctx;
                let depth = branch.depth;

                match category {
                    Categories::Atom => {
                        if branch.atoms.contains(&(current.clone(), true)) {
                            ctx.trace_line(depth + 1, "CLOSED".to_string());
                            break;
                        }
                        if let Some(lctx) = lambda_ctx {
                            let arg = if matches!(
                                lctx,
                                Expression::Lambda { ref term, .. } if matches!(term.as_ref(), Expression::Negated(_))
                            ) {
                                Expression::Negated(Box::new(current))
                            } else {
                                current
                            };
                            let applied = Expression::apply(lctx, arg).simplify()?;
                            branch.agenda.put(applied, None, max_agenda)?;
                        } else {
                            let mut grew = false;
                            let (_f, args) = current.uncurry();
                            for a in args {
                                if branch.accessible_vars.insert(a.clone()) {
                                    grew = true;
                                }
                            }
                            if grew {
                                branch.agenda.mark_alls_fresh();
                            }
                            branch.atoms.insert((current, false));
                        }
                        branch.depth += 1;
                    }
                    Categories::NAtom => {
                        let Expression::Negated(inner) = current else {
                            return Err(inf_err("expected negated atom in NAtom bucket"));
                        };
                        if branch.atoms.contains(&(*inner.clone(), false)) {
                            ctx.trace_line(depth + 1, "CLOSED".to_string());
                            break;
                        }
                        if let Some(lctx) = lambda_ctx {
                            let arg = if matches!(
                                lctx,
                                Expression::Lambda { ref term, .. } if matches!(term.as_ref(), Expression::Negated(_))
                            ) {
                                *inner
                            } else {
                                Expression::Negated(inner)
                            };
                            let applied = Expression::apply(lctx, arg).simplify()?;
                            branch.agenda.put(applied, None, max_agenda)?;
                        } else {
                            let mut grew = false;
                            let (_f, args) = inner.uncurry();
                            for a in args {
                                if branch.accessible_vars.insert(a.clone()) {
                                    grew = true;
                                }
                            }
                            if grew {
                                branch.agenda.mark_alls_fresh();
                            }
                            branch.atoms.insert((*inner, true));
                        }
                        branch.depth += 1;
                    }
                    Categories::Prop => {
                        if branch.atoms.contains(&(current.clone(), true)) {
                            ctx.trace_line(depth + 1, "CLOSED".to_string());
                            break;
                        }
                        branch.atoms.insert((current, false));
                        branch.depth += 1;
                    }
                    Categories::NProp => {
                        let Expression::Negated(inner) = current else {
                            return Err(inf_err("expected negated prop in NProp bucket"));
                        };
                        if branch.atoms.contains(&(*inner.clone(), false)) {
                            ctx.trace_line(depth + 1, "CLOSED".to_string());
                            break;
                        }
                        branch.atoms.insert((*inner, true));
                        branch.depth += 1;
                    }
                    Categories::App => {
                        let (func, args) = current.uncurry();
                        let mut pushed = false;
                        for (i, arg) in args.iter().enumerate() {
                            if !Self::is_atom(arg) {
                                let nv = ctx.fresh_context_var()?;
                                let mut new_ctx = func.clone();
                                for (j, a) in args.iter().enumerate() {
                                    if i == j {
                                        new_ctx = Expression::apply(
                                            new_ctx,
                                            Expression::from_variable(nv.clone()),
                                        );
                                    } else {
                                        new_ctx = Expression::apply(new_ctx, (*a).clone());
                                    }
                                }
                                if let Some(prev_ctx) = lambda_ctx {
                                    new_ctx = Expression::apply(prev_ctx, new_ctx).simplify()?;
                                }
                                let wrapped = Expression::Lambda {
                                    variable: nv,
                                    term: Box::new(new_ctx),
                                };
                                branch
                                    .agenda
                                    .put((*arg).clone(), Some(wrapped), max_agenda)?;
                                pushed = true;
                                break;
                            }
                        }
                        if !pushed {
                            return Err(inf_err(
                                "APP tableau rule invoked without a non-atomic argument",
                            ));
                        }
                        branch.depth += 1;
                    }
                    Categories::NApp => {
                        let Expression::Negated(inner) = current else {
                            return Err(inf_err("expected negated application in NApp bucket"));
                        };
                        let (func, args) = inner.uncurry();
                        let mut pushed = false;
                        for (i, arg) in args.iter().enumerate() {
                            if !Self::is_atom(arg) {
                                let nv = ctx.fresh_context_var()?;
                                let mut new_ctx = func.clone();
                                for (j, a) in args.iter().enumerate() {
                                    if i == j {
                                        new_ctx = Expression::apply(
                                            new_ctx,
                                            Expression::from_variable(nv.clone()),
                                        );
                                    } else {
                                        new_ctx = Expression::apply(new_ctx, (*a).clone());
                                    }
                                }
                                if let Some(prev_ctx) = lambda_ctx {
                                    new_ctx = Expression::apply(prev_ctx, new_ctx).simplify()?;
                                }
                                let wrapped = Expression::Lambda {
                                    variable: nv,
                                    term: Box::new(Expression::Negated(Box::new(new_ctx))),
                                };
                                branch.agenda.put(
                                    Expression::Negated(Box::new((*arg).clone())),
                                    Some(wrapped),
                                    max_agenda,
                                )?;
                                pushed = true;
                                break;
                            }
                        }
                        if !pushed {
                            return Err(inf_err(
                                "NApp tableau rule invoked without a non-atomic argument",
                            ));
                        }
                        branch.depth += 1;
                    }
                    Categories::NEq => {
                        let Expression::Negated(inner) = &current else {
                            return Err(inf_err("expected negated equality in NEq bucket"));
                        };
                        let Expression::Equality { first, second } = inner.as_ref() else {
                            return Err(inf_err("expected equality inside NEq bucket"));
                        };
                        if first == second {
                            ctx.trace_line(depth + 1, "CLOSED".to_string());
                            break;
                        }
                        let mut grew = false;
                        if branch.accessible_vars.insert(first.as_ref().clone()) {
                            grew = true;
                        }
                        if branch.accessible_vars.insert(second.as_ref().clone()) {
                            grew = true;
                        }
                        if grew {
                            branch.agenda.mark_alls_fresh();
                        }
                        let mut exhausted_item = AgendaItem::new(current, lambda_ctx);
                        exhausted_item.exhausted = true;
                        branch
                            .agenda
                            .put_item(Categories::NEq, exhausted_item, max_agenda)?;
                        branch.depth += 1;
                    }
                    Categories::DNeg => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected double negation in DNeg bucket"));
                        };
                        let Expression::Negated(inner) = *outer else {
                            return Err(inf_err("expected inner negation in DNeg bucket"));
                        };
                        branch.agenda.put(*inner, lambda_ctx, max_agenda)?;
                        branch.depth += 1;
                    }
                    Categories::NAll => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected negated universal in NAll bucket"));
                        };
                        let Expression::All { variable, term } = *outer else {
                            return Err(inf_err("expected universal inside NAll bucket"));
                        };
                        let exists = Expression::Exists {
                            variable,
                            term: Box::new(Expression::Negated(term)),
                        };
                        branch.agenda.put_item(
                            Categories::Exists,
                            AgendaItem::new(exists, lambda_ctx),
                            max_agenda,
                        )?;
                        branch.depth += 1;
                    }
                    Categories::NExists => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected negated existential in NExists bucket"));
                        };
                        let Expression::Exists { variable, term } = *outer else {
                            return Err(inf_err("expected existential inside NExists bucket"));
                        };
                        let all = Expression::All {
                            variable,
                            term: Box::new(Expression::Negated(term)),
                        };
                        branch.agenda.put_item(
                            Categories::All,
                            AgendaItem::new(all, lambda_ctx),
                            max_agenda,
                        )?;
                        branch.depth += 1;
                    }
                    Categories::And => {
                        let Expression::And { first, second } = current else {
                            return Err(inf_err("expected conjunction in And bucket"));
                        };
                        branch.agenda.put(*first, lambda_ctx.clone(), max_agenda)?;
                        branch.agenda.put(*second, lambda_ctx, max_agenda)?;
                        branch.depth += 1;
                    }
                    Categories::NOr => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected negated disjunction in NOr bucket"));
                        };
                        let Expression::Or { first, second } = *outer else {
                            return Err(inf_err("expected disjunction inside NOr bucket"));
                        };
                        branch.agenda.put(
                            Expression::Negated(first),
                            lambda_ctx.clone(),
                            max_agenda,
                        )?;
                        branch
                            .agenda
                            .put(Expression::Negated(second), lambda_ctx, max_agenda)?;
                        branch.depth += 1;
                    }
                    Categories::NImp => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected negated implication in NImp bucket"));
                        };
                        let Expression::Imp { first, second } = *outer else {
                            return Err(inf_err("expected implication inside NImp bucket"));
                        };
                        branch.agenda.put(*first, lambda_ctx.clone(), max_agenda)?;
                        branch
                            .agenda
                            .put(Expression::Negated(second), lambda_ctx, max_agenda)?;
                        branch.depth += 1;
                    }
                    Categories::Or => {
                        let Expression::Or { first, second } = current else {
                            return Err(inf_err("expected disjunction in Or bucket"));
                        };
                        let mut right_agenda = branch.agenda.clone();
                        branch.agenda.put(*first, lambda_ctx.clone(), max_agenda)?;
                        right_agenda.put(*second, lambda_ctx, max_agenda)?;
                        branches.push(Branch {
                            agenda: right_agenda,
                            accessible_vars: branch.accessible_vars.clone(),
                            atoms: branch.atoms.clone(),
                            depth: depth + 1,
                        });
                        branch.depth += 1;
                    }
                    Categories::Imp => {
                        let Expression::Imp { first, second } = current else {
                            return Err(inf_err("expected implication in Imp bucket"));
                        };
                        let mut right_agenda = branch.agenda.clone();
                        branch.agenda.put(
                            Expression::Negated(first),
                            lambda_ctx.clone(),
                            max_agenda,
                        )?;
                        right_agenda.put(*second, lambda_ctx, max_agenda)?;
                        branches.push(Branch {
                            agenda: right_agenda,
                            accessible_vars: branch.accessible_vars.clone(),
                            atoms: branch.atoms.clone(),
                            depth: depth + 1,
                        });
                        branch.depth += 1;
                    }
                    Categories::NAnd => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected negated conjunction in NAnd bucket"));
                        };
                        let Expression::And { first, second } = *outer else {
                            return Err(inf_err("expected conjunction inside NAnd bucket"));
                        };
                        let mut right_agenda = branch.agenda.clone();
                        branch.agenda.put(
                            Expression::Negated(first),
                            lambda_ctx.clone(),
                            max_agenda,
                        )?;
                        right_agenda.put(Expression::Negated(second), lambda_ctx, max_agenda)?;
                        branches.push(Branch {
                            agenda: right_agenda,
                            accessible_vars: branch.accessible_vars.clone(),
                            atoms: branch.atoms.clone(),
                            depth: depth + 1,
                        });
                        branch.depth += 1;
                    }
                    Categories::Iff => {
                        let Expression::Iff { first, second } = current else {
                            return Err(inf_err("expected biconditional in Iff bucket"));
                        };
                        let mut right_agenda = branch.agenda.clone();
                        branch
                            .agenda
                            .put(*first.clone(), lambda_ctx.clone(), max_agenda)?;
                        branch
                            .agenda
                            .put(*second.clone(), lambda_ctx.clone(), max_agenda)?;
                        right_agenda.put(
                            Expression::Negated(first),
                            lambda_ctx.clone(),
                            max_agenda,
                        )?;
                        right_agenda.put(Expression::Negated(second), lambda_ctx, max_agenda)?;
                        branches.push(Branch {
                            agenda: right_agenda,
                            accessible_vars: branch.accessible_vars.clone(),
                            atoms: branch.atoms.clone(),
                            depth: depth + 1,
                        });
                        branch.depth += 1;
                    }
                    Categories::NIff => {
                        let Expression::Negated(outer) = current else {
                            return Err(inf_err("expected negated biconditional in NIff bucket"));
                        };
                        let Expression::Iff { first, second } = *outer else {
                            return Err(inf_err("expected biconditional inside NIff bucket"));
                        };
                        let mut right_agenda = branch.agenda.clone();
                        branch
                            .agenda
                            .put(*first.clone(), lambda_ctx.clone(), max_agenda)?;
                        branch.agenda.put(
                            Expression::Negated(second.clone()),
                            lambda_ctx.clone(),
                            max_agenda,
                        )?;
                        right_agenda.put(
                            Expression::Negated(first),
                            lambda_ctx.clone(),
                            max_agenda,
                        )?;
                        right_agenda.put(*second, lambda_ctx, max_agenda)?;
                        branches.push(Branch {
                            agenda: right_agenda,
                            accessible_vars: branch.accessible_vars.clone(),
                            atoms: branch.atoms.clone(),
                            depth: depth + 1,
                        });
                        branch.depth += 1;
                    }
                    Categories::Eq => {
                        let Expression::Equality { first, second } = current else {
                            return Err(inf_err("expected equality in Eq bucket"));
                        };
                        branch.agenda.put_atoms(&branch.atoms, max_agenda)?;
                        branch.agenda.replace_all(&first, &second, max_agenda)?;
                        branch.accessible_vars.remove(&first);
                        branch.accessible_vars.insert(*second);
                        branch.agenda.mark_neqs_fresh();
                        branch.atoms.clear();
                        branch.depth += 1;
                    }
                    Categories::Exists => {
                        let Expression::Exists { variable, term } = current else {
                            return Err(inf_err("expected existential in Exists bucket"));
                        };
                        let fresh = ctx.fresh_indvar(Some(&variable))?;
                        let instantiated = term.replace(&variable, &fresh, false, true)?;
                        branch.agenda.put(instantiated, lambda_ctx, max_agenda)?;
                        branch.agenda.mark_alls_fresh();
                        branch.accessible_vars.insert(fresh);
                        branch.depth += 1;
                    }
                    Categories::All => {
                        let Expression::All {
                            ref variable,
                            ref term,
                        } = current
                        else {
                            return Err(inf_err("expected universal in All bucket"));
                        };
                        let mut used_vars = item.used_vars;
                        if !branch.accessible_vars.is_empty() {
                            let next_var = branch
                                .accessible_vars
                                .iter()
                                .find(|v| !used_vars.contains(*v))
                                .cloned();
                            if let Some(var_to_use) = next_var {
                                ctx.trace_line(depth + 2, format!("--> Using '{var_to_use}'"));
                                used_vars.insert(var_to_use.clone());
                                let inst = term.replace(variable, &var_to_use, false, true)?;
                                branch.agenda.put(inst, lambda_ctx.clone(), max_agenda)?;
                                let updated_item = AgendaItem {
                                    expr: current,
                                    lambda_ctx,
                                    used_vars,
                                    exhausted: false,
                                };
                                branch.agenda.put_item(
                                    Categories::All,
                                    updated_item,
                                    max_agenda,
                                )?;
                            } else {
                                ctx.trace_line(depth + 2, "--> Variables Exhausted".to_string());
                                let exhausted_item = AgendaItem {
                                    expr: current,
                                    lambda_ctx,
                                    used_vars,
                                    exhausted: true,
                                };
                                branch.agenda.put_item(
                                    Categories::All,
                                    exhausted_item,
                                    max_agenda,
                                )?;
                            }
                        } else {
                            let fresh = ctx.fresh_indvar(Some(variable))?;
                            ctx.trace_line(depth + 2, format!("--> Using '{fresh}'"));
                            used_vars.insert(fresh.clone());
                            let inst = term.replace(variable, &fresh, false, true)?;
                            branch.agenda.put(inst, lambda_ctx.clone(), max_agenda)?;
                            let updated_item = AgendaItem {
                                expr: current,
                                lambda_ctx,
                                used_vars,
                                exhausted: false,
                            };
                            branch
                                .agenda
                                .put_item(Categories::All, updated_item, max_agenda)?;
                            branch.agenda.mark_alls_fresh();
                            branch.accessible_vars.insert(fresh);
                        }
                        branch.depth += 1;
                    }
                }
            }
        }
        Ok(true)
    }
}

impl Prover for TableauProver {
    fn prove_with_trace(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<ProofResult> {
        let mut ctx = Context::new(self.limits)?;
        let mut agenda = Agenda::new();
        let max_agenda = self.limits.max_agenda_size();

        if let Some(g) = goal {
            ctx.seed_from(g);
            agenda.put(Expression::Negated(Box::new(g.clone())), None, max_agenda)?;
        }
        for a in assumptions {
            ctx.seed_from(a);
        }
        agenda.put_all(assumptions, max_agenda)?;

        let proved = self.attempt_proof(agenda, &mut ctx)?;
        Ok(ProofResult::new(proved, ctx.trace_lines.join("\n")))
    }
}

fn categorize(expr: &Expression) -> Result<Categories> {
    match expr {
        Expression::Negated(inner) => categorize_negated(inner),
        Expression::FunctionVariable(_) | Expression::Constant(_) => Ok(Categories::Prop),
        e if TableauProver::is_atom(e) => Ok(Categories::Atom),
        Expression::All { .. } => Ok(Categories::All),
        Expression::And { .. } => Ok(Categories::And),
        Expression::Or { .. } => Ok(Categories::Or),
        Expression::Imp { .. } => Ok(Categories::Imp),
        Expression::Iff { .. } => Ok(Categories::Iff),
        Expression::Equality { .. } => Ok(Categories::Eq),
        Expression::Exists { .. } => Ok(Categories::Exists),
        Expression::Application { .. } => Ok(Categories::App),
        other => Err(inf_err(format!("cannot categorize expression '{other}'"))),
    }
}

fn categorize_negated(inner: &Expression) -> Result<Categories> {
    match inner {
        Expression::Negated(_) => Ok(Categories::DNeg),
        Expression::FunctionVariable(_) | Expression::Constant(_) => Ok(Categories::NProp),
        e if TableauProver::is_atom(e) => Ok(Categories::NAtom),
        Expression::All { .. } => Ok(Categories::NAll),
        Expression::And { .. } => Ok(Categories::NAnd),
        Expression::Or { .. } => Ok(Categories::NOr),
        Expression::Imp { .. } => Ok(Categories::NImp),
        Expression::Iff { .. } => Ok(Categories::NIff),
        Expression::Equality { .. } => Ok(Categories::NEq),
        Expression::Exists { .. } => Ok(Categories::NExists),
        Expression::Application { .. } => Ok(Categories::NApp),
        other => Err(inf_err(format!(
            "cannot categorize negated expression '-{other}'"
        ))),
    }
}
