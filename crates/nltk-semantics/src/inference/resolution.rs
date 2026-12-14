//! Pure safe Rust first-order resolution theorem prover (`ResolutionProver`, `Clause`,
//! `clausify`, `most_general_unification`) with Issue #2699 soundness guard and
//! deterministic [`SemanticsLimits`] enforcement.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::logic::{Expression, Variable, unique_variable};
use nltk_resf_infra::{NltkError, Result};

use crate::inference::api::{ProofResult, Prover};
use crate::limits::SemanticsLimits;
use crate::sem::skolemize::{collect_all_vars, skolemize};

// DD:DQ-139 — Enforce SemanticsLimits::max_clauses and max_prover_steps without global counters.
// DD:DQ-146 — Implement ResolutionProver, Clause, clausify, most_general_unification, and Issue #2699 soundness guard.

fn inf_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("inference", msg)
}

/// Predicate name recognized by [`ResolutionProver::find_answers`].
pub const ANSWER_KEY: &str = "ANSWER";

/// Substitution map for first-order resolution unification (`BTreeMap` deterministic ordering).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResolutionBindings {
    map: BTreeMap<Variable, Expression>,
}

impl ResolutionBindings {
    /// Create an empty [`ResolutionBindings`] map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow the underlying deterministic substitution map.
    pub fn as_map(&self) -> &BTreeMap<Variable, Expression> {
        &self.map
    }

    /// Return the number of variable bindings.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Return `true` if empty.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Resolve `var` transitively through chained variable bindings with cycle protection.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn resolve(&self, var: &Variable) -> Result<Option<Expression>> {
        let Some(mut cur) = self.map.get(var).cloned() else {
            return Ok(None);
        };
        let mut visited = BTreeSet::new();
        visited.insert(var.clone());
        while let Some(next_var) = cur.as_variable() {
            if let Some(bound) = self.map.get(next_var) {
                if !visited.insert(next_var.clone()) {
                    return Err(inf_err(format!(
                        "cycle detected in resolution bindings involving '{next_var}'"
                    )));
                }
                cur = bound.clone();
            } else {
                break;
            }
        }
        Ok(Some(cur))
    }

    /// Bind `var -> expr` consistently, returning `Err` on contradiction.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn bind(&mut self, var: Variable, expr: Expression) -> Result<()> {
        if expr.as_variable() == Some(&var) {
            return Ok(());
        }
        if let Some(existing) = self.resolve(&var)? {
            if existing == expr {
                return Ok(());
            }
            if let Expression::IndividualVariable(other_var) = &expr {
                let back_expr = Expression::from_variable(var.clone());
                if let Some(other_existing) = self.resolve(other_var)? {
                    if other_existing == back_expr {
                        return Ok(());
                    }
                    return Err(inf_err(format!(
                        "variable '{var}' already bound to '{existing}', cannot bind to '{expr}'"
                    )));
                }
                self.map.insert(other_var.clone(), back_expr);
                return Ok(());
            }
            return Err(inf_err(format!(
                "variable '{var}' already bound to '{existing}', cannot bind to '{expr}'"
            )));
        }
        self.map.insert(var, expr);
        Ok(())
    }

    /// Combine two binding maps consistently.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn combine(&self, other: &Self) -> Result<Self> {
        let mut combined = self.clone();
        for (v, e) in &other.map {
            combined.bind(v.clone(), e.clone())?;
        }
        Ok(combined)
    }

    /// Apply all bindings in this map to `expr`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn apply(&self, expr: &Expression) -> Result<Expression> {
        let mut current = expr.clone();
        for var in self.map.keys() {
            if let Some(val) = self.resolve(var)? {
                current = current.replace(var, &val, false, true)?;
            }
        }
        Ok(current)
    }
}

impl fmt::Display for ResolutionBindings {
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

/// Compute the most general unifier (MGU) of `a` and `b` consistent with `bindings`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn most_general_unification(
    a: &Expression,
    b: &Expression,
    bindings: Option<&ResolutionBindings>,
) -> Result<ResolutionBindings> {
    let base = bindings.cloned().unwrap_or_default();
    let a_sub = base.apply(a)?;
    let b_sub = base.apply(b)?;
    mgu_inner(&a_sub, &b_sub, base)
}

fn mgu_inner(
    a: &Expression,
    b: &Expression,
    bindings: ResolutionBindings,
) -> Result<ResolutionBindings> {
    if a == b {
        return Ok(bindings);
    }
    if let Expression::IndividualVariable(v) = a {
        return mgu_var(v, b, bindings);
    }
    if let Expression::IndividualVariable(v) = b {
        return mgu_var(v, a, bindings);
    }
    if let (
        Expression::Application {
            function: f1,
            argument: a1,
        },
        Expression::Application {
            function: f2,
            argument: a2,
        },
    ) = (a, b)
    {
        let b1 = mgu_inner(f1, f2, bindings)?;
        let a1_sub = b1.apply(a1)?;
        let a2_sub = b1.apply(a2)?;
        return mgu_inner(&a1_sub, &a2_sub, b1);
    }
    Err(inf_err(format!("'{a}' cannot be unified with '{b}'")))
}

fn mgu_var(
    var: &Variable,
    expr: &Expression,
    bindings: ResolutionBindings,
) -> Result<ResolutionBindings> {
    if expr.free().contains(var) || expr.constants().contains(var) {
        return Err(inf_err(format!(
            "occurs check failed: '{var}' appears in '{expr}'"
        )));
    }
    let mut single = ResolutionBindings::new();
    single.bind(var.clone(), expr.clone())?;
    single.combine(&bindings)
}

/// Disjunction of first-order literals `{L1, L2, ...}` with optional parent derivation indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clause {
    literals: Vec<Expression>,
    parents: Option<(usize, usize)>,
}

impl Clause {
    /// Construct a [`Clause`] from its literal list.
    pub fn new(literals: Vec<Expression>) -> Self {
        Self {
            literals,
            parents: None,
        }
    }

    /// Borrow the literals in this clause.
    pub fn literals(&self) -> &[Expression] {
        &self.literals
    }

    /// Return the number of literals in this clause.
    pub fn len(&self) -> usize {
        self.literals.len()
    }

    /// Return `true` if this is the empty clause `{}` (contradiction).
    pub fn is_empty(&self) -> bool {
        self.literals.is_empty()
    }

    /// Return the 1-based parent clause indices `(i, j)` if derived by resolution.
    pub fn parents(&self) -> Option<(usize, usize)> {
        self.parents
    }

    /// Collect all free variables and constants appearing in this clause.
    pub fn free(&self) -> BTreeSet<Variable> {
        let mut out = BTreeSet::new();
        for lit in &self.literals {
            out.extend(lit.free());
            out.extend(lit.constants());
        }
        out
    }

    /// Replace occurrences of `var` with `expr` across all literals.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn replace(&self, var: &Variable, expr: &Expression) -> Result<Self> {
        let mut out = Vec::with_capacity(self.literals.len());
        for lit in &self.literals {
            out.push(lit.replace(var, expr, false, true)?);
        }
        Ok(Self::new(out))
    }

    /// Apply `bindings` to every literal in this clause.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn substitute_bindings(&self, bindings: &ResolutionBindings) -> Result<Self> {
        let mut out = Vec::with_capacity(self.literals.len());
        for lit in &self.literals {
            out.push(bindings.apply(lit)?);
        }
        Ok(Self::new(out))
    }

    /// Return `true` if this clause contains exact complementary literals `P` and `-P`.
    pub fn is_tautology(&self) -> bool {
        for (i, a) in self.literals.iter().enumerate() {
            if matches!(a, Expression::Equality { .. }) {
                continue;
            }
            for b in &self.literals[i + 1..] {
                match (a, b) {
                    (Expression::Negated(at), other) if at.as_ref() == other => return true,
                    (other, Expression::Negated(bt)) if other == bt.as_ref() => return true,
                    _ => {}
                }
            }
        }
        false
    }

    /// Return `true` if every literal in `self` appears verbatim in `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.literals.iter().all(|lit| other.literals.contains(lit))
    }

    /// Return `true` if there is a substitution unifying every literal of `self` into `other`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn subsumes(&self, other: &Self) -> Result<bool> {
        let mut steps = 0usize;
        self.subsumes_bounded(other, &mut steps, &SemanticsLimits::default())
    }

    fn subsumes_bounded(
        &self,
        other: &Self,
        steps: &mut usize,
        limits: &SemanticsLimits,
    ) -> Result<bool> {
        let negated_other: Vec<Expression> = other
            .literals
            .iter()
            .map(|atom| match atom {
                Expression::Negated(t) => t.as_ref().clone(),
                pos => Expression::Negated(Box::new(pos.clone())),
            })
            .collect();
        let mut found = false;
        iterate_first_subsumes(
            &self.literals,
            &negated_other,
            &ResolutionBindings::new(),
            &[],
            &[],
            &mut found,
            steps,
            limits,
        )?;
        Ok(found)
    }

    /// Resolve `self` with `other`, returning all non-subsumed resolvents under default limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn unify(&self, other: &Self) -> Result<Vec<Self>> {
        let mut steps = 0usize;
        self.unify_bounded(other, &mut steps, &SemanticsLimits::default())
    }

    fn unify_bounded(
        &self,
        other: &Self,
        steps: &mut usize,
        limits: &SemanticsLimits,
    ) -> Result<Vec<Self>> {
        let mut raw_clauses = Vec::new();
        iterate_first_resolve(
            &self.literals,
            &other.literals,
            &ResolutionBindings::new(),
            &[],
            &[],
            &[],
            &[],
            &mut raw_clauses,
            steps,
            limits,
        )?;

        // Remove subsumed resolvents deterministically.
        let mut subsumed = vec![false; raw_clauses.len()];
        for i in 0..raw_clauses.len() {
            if subsumed[i] {
                continue;
            }
            for j in 0..raw_clauses.len() {
                if i != j
                    && !subsumed[j]
                    && raw_clauses[i].subsumes_bounded(&raw_clauses[j], steps, limits)?
                {
                    subsumed[j] = true;
                }
            }
        }
        let mut result = Vec::new();
        for (idx, c) in raw_clauses.into_iter().enumerate() {
            if !subsumed[idx] {
                result.push(c);
            }
        }
        Ok(result)
    }
}

impl fmt::Display for Clause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (idx, lit) in self.literals.iter().enumerate() {
            if idx > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{lit}")?;
        }
        f.write_str("}")
    }
}

fn check_step(steps: &mut usize, limits: &SemanticsLimits) -> Result<()> {
    *steps += 1;
    if *steps > limits.max_prover_steps() {
        return Err(inf_err(format!(
            "resolution proof exceeded max_prover_steps ({})",
            limits.max_prover_steps()
        )));
    }
    Ok(())
}

struct UnifyTermsOutcome {
    bindings: ResolutionBindings,
    used_left: Vec<Expression>,
    used_right: Vec<Expression>,
    unused_left: Vec<Expression>,
    unused_right: Vec<Expression>,
}

fn unify_terms(
    a: &Expression,
    b: &Expression,
    bindings: &ResolutionBindings,
    used_left: &[Expression],
    used_right: &[Expression],
) -> Option<UnifyTermsOutcome> {
    let is_pos_atom = |e: &Expression| {
        matches!(
            e,
            Expression::Application { .. }
                | Expression::FunctionVariable(_)
                | Expression::Constant(_)
        )
    };

    if let Expression::Negated(at) = a
        && is_pos_atom(b)
    {
        if let Ok(new_b) = most_general_unification(at, b, Some(bindings)) {
            let mut ul = used_left.to_vec();
            ul.push(a.clone());
            let mut ur = used_right.to_vec();
            ur.push(b.clone());
            return Some(UnifyTermsOutcome {
                bindings: new_b,
                used_left: ul,
                used_right: ur,
                unused_left: Vec::new(),
                unused_right: Vec::new(),
            });
        }
    } else if is_pos_atom(a)
        && let Expression::Negated(bt) = b
    {
        if let Ok(new_b) = most_general_unification(a, bt, Some(bindings)) {
            let mut ul = used_left.to_vec();
            ul.push(a.clone());
            let mut ur = used_right.to_vec();
            ur.push(b.clone());
            return Some(UnifyTermsOutcome {
                bindings: new_b,
                used_left: ul,
                used_right: ur,
                unused_left: Vec::new(),
                unused_right: Vec::new(),
            });
        }
    } else if let Expression::Equality { first, second } = a
        && let Some(lhs_var) = first.as_variable()
    {
        let mut eq_b = ResolutionBindings::new();
        if eq_b.bind(lhs_var.clone(), second.as_ref().clone()).is_ok()
            && let Ok(combined) = bindings.combine(&eq_b)
        {
            let mut ul = used_left.to_vec();
            ul.push(a.clone());
            return Some(UnifyTermsOutcome {
                bindings: combined,
                used_left: ul,
                used_right: used_right.to_vec(),
                unused_left: Vec::new(),
                unused_right: vec![b.clone()],
            });
        }
    } else if let Expression::Equality { first, second } = b
        && let Some(lhs_var) = first.as_variable()
    {
        let mut eq_b = ResolutionBindings::new();
        if eq_b.bind(lhs_var.clone(), second.as_ref().clone()).is_ok()
            && let Ok(combined) = bindings.combine(&eq_b)
        {
            let mut ur = used_right.to_vec();
            ur.push(b.clone());
            return Some(UnifyTermsOutcome {
                bindings: combined,
                used_left: used_left.to_vec(),
                used_right: ur,
                unused_left: vec![a.clone()],
                unused_right: Vec::new(),
            });
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn complete_unify_path(
    first: &[Expression],
    second: &[Expression],
    bindings: &ResolutionBindings,
    used_left: &[Expression],
    used_right: &[Expression],
    skipped_left: &[Expression],
    skipped_right: &[Expression],
    out: &mut Vec<Clause>,
) -> Result<()> {
    if used_left.is_empty() && used_right.is_empty() {
        return Ok(());
    }
    // Issue #2699 soundness guard: removing multiple complementary pairs in one step is sound
    // only if all resolved non-equality literals factor (unify) to the same pivot literal.
    let resolved: Vec<&Expression> = used_left
        .iter()
        .filter(|atom| !matches!(atom, Expression::Equality { .. }))
        .collect();
    let mut final_bindings = bindings.clone();
    if let Some((pivot, rest)) = resolved.split_first() {
        let pivot_neg = matches!(pivot, Expression::Negated(_));
        let pivot_atom = match pivot {
            Expression::Negated(t) => t.as_ref(),
            other => *other,
        };
        for atom in rest {
            let atom_neg = matches!(atom, Expression::Negated(_));
            if pivot_neg != atom_neg {
                return Ok(());
            }
            let atom_core = match atom {
                Expression::Negated(t) => t.as_ref(),
                other => *other,
            };
            let left_sub = final_bindings.apply(pivot_atom)?;
            let right_sub = final_bindings.apply(atom_core)?;
            match most_general_unification(&left_sub, &right_sub, None) {
                Ok(factor_b) => match final_bindings.combine(&factor_b) {
                    Ok(merged) => final_bindings = merged,
                    Err(_) => return Ok(()),
                },
                Err(_) => return Ok(()),
            }
        }
    }
    let mut combined =
        Vec::with_capacity(skipped_left.len() + skipped_right.len() + first.len() + second.len());
    combined.extend_from_slice(skipped_left);
    combined.extend_from_slice(skipped_right);
    combined.extend_from_slice(first);
    combined.extend_from_slice(second);
    let clause = Clause::new(combined).substitute_bindings(&final_bindings)?;
    out.push(clause);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn iterate_first_resolve(
    first: &[Expression],
    second: &[Expression],
    bindings: &ResolutionBindings,
    used_left: &[Expression],
    used_right: &[Expression],
    skipped_left: &[Expression],
    skipped_right: &[Expression],
    out: &mut Vec<Clause>,
    steps: &mut usize,
    limits: &SemanticsLimits,
) -> Result<()> {
    check_step(steps, limits)?;
    if first.is_empty() || second.is_empty() {
        return complete_unify_path(
            first,
            second,
            bindings,
            used_left,
            used_right,
            skipped_left,
            skipped_right,
            out,
        );
    }

    iterate_second_resolve(
        first,
        second,
        bindings,
        used_left,
        used_right,
        skipped_left,
        skipped_right,
        out,
        steps,
        limits,
    )?;

    let mut next_skipped_left = skipped_left.to_vec();
    next_skipped_left.push(first[0].clone());
    iterate_first_resolve(
        &first[1..],
        second,
        bindings,
        used_left,
        used_right,
        &next_skipped_left,
        skipped_right,
        out,
        steps,
        limits,
    )?;

    if let Some(outcome) = unify_terms(&first[0], &second[0], bindings, used_left, used_right) {
        let mut next_first = first[1..].to_vec();
        next_first.extend_from_slice(skipped_left);
        next_first.extend(outcome.unused_left);
        let mut next_second = second[1..].to_vec();
        next_second.extend_from_slice(skipped_right);
        next_second.extend(outcome.unused_right);
        iterate_first_resolve(
            &next_first,
            &next_second,
            &outcome.bindings,
            &outcome.used_left,
            &outcome.used_right,
            &[],
            &[],
            out,
            steps,
            limits,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn iterate_second_resolve(
    first: &[Expression],
    second: &[Expression],
    bindings: &ResolutionBindings,
    used_left: &[Expression],
    used_right: &[Expression],
    skipped_left: &[Expression],
    skipped_right: &[Expression],
    out: &mut Vec<Clause>,
    steps: &mut usize,
    limits: &SemanticsLimits,
) -> Result<()> {
    check_step(steps, limits)?;
    if first.is_empty() || second.is_empty() {
        return complete_unify_path(
            first,
            second,
            bindings,
            used_left,
            used_right,
            skipped_left,
            skipped_right,
            out,
        );
    }

    let mut next_skipped_right = skipped_right.to_vec();
    next_skipped_right.push(second[0].clone());
    iterate_second_resolve(
        first,
        &second[1..],
        bindings,
        used_left,
        used_right,
        skipped_left,
        &next_skipped_right,
        out,
        steps,
        limits,
    )?;

    if let Some(outcome) = unify_terms(&first[0], &second[0], bindings, used_left, used_right) {
        let mut next_first = first[1..].to_vec();
        next_first.extend_from_slice(skipped_left);
        next_first.extend(outcome.unused_left);
        let mut next_second = second[1..].to_vec();
        next_second.extend_from_slice(skipped_right);
        next_second.extend(outcome.unused_right);
        iterate_second_resolve(
            &next_first,
            &next_second,
            &outcome.bindings,
            &outcome.used_left,
            &outcome.used_right,
            &[],
            &[],
            out,
            steps,
            limits,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn iterate_first_subsumes(
    first: &[Expression],
    second: &[Expression],
    bindings: &ResolutionBindings,
    skipped_left: &[Expression],
    skipped_right: &[Expression],
    found: &mut bool,
    steps: &mut usize,
    limits: &SemanticsLimits,
) -> Result<()> {
    if *found {
        return Ok(());
    }
    check_step(steps, limits)?;
    if first.is_empty() || second.is_empty() {
        if skipped_left.is_empty() && first.is_empty() {
            *found = true;
        }
        return Ok(());
    }

    iterate_second_subsumes(
        first,
        second,
        bindings,
        skipped_left,
        skipped_right,
        found,
        steps,
        limits,
    )?;
    if *found {
        return Ok(());
    }

    if let Some(outcome) = unify_terms(&first[0], &second[0], bindings, &[], &[]) {
        let mut next_first = first[1..].to_vec();
        next_first.extend_from_slice(skipped_left);
        next_first.extend(outcome.unused_left);
        let mut next_second = second[1..].to_vec();
        next_second.extend_from_slice(skipped_right);
        next_second.extend(outcome.unused_right);
        iterate_first_subsumes(
            &next_first,
            &next_second,
            &outcome.bindings,
            &[],
            &[],
            found,
            steps,
            limits,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn iterate_second_subsumes(
    first: &[Expression],
    second: &[Expression],
    bindings: &ResolutionBindings,
    skipped_left: &[Expression],
    skipped_right: &[Expression],
    found: &mut bool,
    steps: &mut usize,
    limits: &SemanticsLimits,
) -> Result<()> {
    if *found {
        return Ok(());
    }
    check_step(steps, limits)?;
    if first.is_empty() || second.is_empty() {
        if skipped_left.is_empty() && first.is_empty() {
            *found = true;
        }
        return Ok(());
    }

    let mut next_skipped_right = skipped_right.to_vec();
    next_skipped_right.push(second[0].clone());
    iterate_second_subsumes(
        first,
        &second[1..],
        bindings,
        skipped_left,
        &next_skipped_right,
        found,
        steps,
        limits,
    )?;
    if *found {
        return Ok(());
    }

    if let Some(outcome) = unify_terms(&first[0], &second[0], bindings, &[], &[]) {
        let mut next_first = first[1..].to_vec();
        next_first.extend_from_slice(skipped_left);
        next_first.extend(outcome.unused_left);
        let mut next_second = second[1..].to_vec();
        next_second.extend_from_slice(skipped_right);
        next_second.extend(outcome.unused_right);
        iterate_second_subsumes(
            &next_first,
            &next_second,
            &outcome.bindings,
            &[],
            &[],
            found,
            steps,
            limits,
        )?;
    }
    Ok(())
}

/// Skolemize `expression`, convert to CNF clauses, and standardize variables apart
/// deterministically (no global counter).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn clausify(expression: &Expression) -> Result<Vec<Clause>> {
    let mut used = BTreeSet::new();
    collect_all_vars(expression, &mut used);
    clausify_with_used(expression, &mut used)
}

fn clausify_with_used(
    expression: &Expression,
    used_vars: &mut BTreeSet<Variable>,
) -> Result<Vec<Clause>> {
    let skolemized = skolemize(expression)?;
    collect_all_vars(&skolemized, used_vars);
    let raw_clauses = split_cnf_clauses(&skolemized)?;
    let mut standardized = Vec::with_capacity(raw_clauses.len());
    for mut clause in raw_clauses {
        let free_vars: Vec<Variable> = clause
            .free()
            .into_iter()
            .filter(Variable::is_indvar)
            .collect();
        for free in free_vars {
            let fresh = unique_variable(Some(&free), used_vars)?;
            used_vars.insert(fresh.clone());
            clause = clause.replace(&free, &Expression::from_variable(fresh))?;
        }
        standardized.push(clause);
    }
    Ok(standardized)
}

fn split_cnf_clauses(expr: &Expression) -> Result<Vec<Clause>> {
    match expr {
        Expression::And { first, second } => {
            let mut left = split_cnf_clauses(first)?;
            let right = split_cnf_clauses(second)?;
            left.extend(right);
            Ok(left)
        }
        Expression::Or { first, second } => {
            let left = split_cnf_clauses(first)?;
            let right = split_cnf_clauses(second)?;
            if left.len() != 1 || right.len() != 1 {
                return Err(inf_err("expected flattened CNF disjunction in clausify"));
            }
            let mut lits = left[0].literals.clone();
            lits.extend(right[0].literals.clone());
            Ok(vec![Clause::new(lits)])
        }
        Expression::Equality { .. }
        | Expression::Application { .. }
        | Expression::FunctionVariable(_)
        | Expression::Constant(_) => Ok(vec![Clause::new(vec![expr.clone()])]),
        Expression::Negated(inner) => match inner.as_ref() {
            Expression::Equality { .. }
            | Expression::Application { .. }
            | Expression::FunctionVariable(_)
            | Expression::Constant(_) => Ok(vec![Clause::new(vec![expr.clone()])]),
            _ => Err(inf_err(format!("cannot clausify expression '{expr}'"))),
        },
        _ => Err(inf_err(format!("cannot clausify expression '{expr}'"))),
    }
}

/// Pure safe Rust binary resolution theorem prover enforcing [`SemanticsLimits`].
#[derive(Debug, Clone, Default)]
pub struct ResolutionProver {
    limits: SemanticsLimits,
}

impl ResolutionProver {
    /// Create a [`ResolutionProver`] with default [`SemanticsLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`ResolutionProver`] with explicit [`SemanticsLimits`].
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

    /// Run resolution and extract grounded `ANSWER(x)` terms from derived unit clauses.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn find_answers(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<BTreeSet<Expression>> {
        let (_proved, clauses) = self.run_resolution(goal, assumptions)?;
        let answer_var = Variable::new(ANSWER_KEY)?;
        let answer_expr = Expression::from_variable(answer_var);
        let mut answers = BTreeSet::new();
        for clause in &clauses {
            if clause.len() == 1
                && let Expression::Application { function, argument } = &clause.literals[0]
                && function.as_ref() == &answer_expr
                && !matches!(argument.as_ref(), Expression::IndividualVariable(_))
            {
                answers.insert(argument.as_ref().clone());
            }
        }
        Ok(answers)
    }

    fn run_resolution(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<(bool, Vec<Clause>)> {
        self.limits.validate()?;
        let mut used_vars = BTreeSet::new();
        if let Some(g) = goal {
            collect_all_vars(g, &mut used_vars);
        }
        for a in assumptions {
            collect_all_vars(a, &mut used_vars);
        }

        let mut clauses: Vec<Clause> = Vec::new();
        if let Some(g) = goal {
            let neg_goal = Expression::Negated(Box::new(g.clone()));
            clauses.extend(clausify_with_used(&neg_goal, &mut used_vars)?);
        }
        for a in assumptions {
            clauses.extend(clausify_with_used(a, &mut used_vars)?);
        }
        if clauses.len() > self.limits.max_clauses() {
            return Err(inf_err(format!(
                "initial clause count ({}) exceeds max_clauses ({})",
                clauses.len(),
                self.limits.max_clauses()
            )));
        }

        let mut tried: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut steps = 0usize;
        let mut i = 0usize;

        while i < clauses.len() {
            if !clauses[i].is_tautology() {
                let mut j = match tried.get(&i).and_then(|v| v.last()) {
                    Some(&last) => last + 1,
                    None => i + 1,
                };
                let mut restarted = false;
                while j < clauses.len() {
                    if i != j && j > 0 && !clauses[j].is_tautology() {
                        check_step(&mut steps, &self.limits)?;
                        tried.entry(i).or_default().push(j);
                        let newclauses =
                            clauses[i].unify_bounded(&clauses[j], &mut steps, &self.limits)?;
                        if !newclauses.is_empty() {
                            let mut added_any = false;
                            for mut nc in newclauses {
                                if clauses
                                    .iter()
                                    .any(|existing| existing.literals == nc.literals)
                                {
                                    continue;
                                }
                                if clauses.len() >= self.limits.max_clauses() {
                                    return Err(inf_err(format!(
                                        "resolution proof exceeded max_clauses ({})",
                                        self.limits.max_clauses()
                                    )));
                                }
                                nc.parents = Some((i + 1, j + 1));
                                let is_empty = nc.is_empty();
                                clauses.push(nc);
                                added_any = true;
                                if is_empty {
                                    return Ok((true, clauses));
                                }
                            }
                            if added_any {
                                i = 0;
                                restarted = true;
                                break;
                            }
                        }
                    }
                    j += 1;
                }
                if restarted {
                    continue;
                }
            }
            i += 1;
        }
        Ok((false, clauses))
    }
}

impl Prover for ResolutionProver {
    fn prove_with_trace(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<ProofResult> {
        let (proved, clauses) = self.run_resolution(goal, assumptions)?;
        let trace = decorate_clauses(&clauses);
        Ok(ProofResult::new(proved, trace))
    }
}

/// Format derived resolution clauses using upstream `[seq] {clause} parents [Tautology]` layout.
pub fn decorate_clauses(clauses: &[Clause]) -> String {
    if clauses.is_empty() {
        return String::new();
    }
    let rendered: Vec<String> = clauses.iter().map(ToString::to_string).collect();
    let max_clause_len = rendered.iter().map(String::len).max().unwrap_or(0);
    let max_seq_len = clauses.len().to_string().len();

    let mut out = String::new();
    for (idx, (clause, text)) in clauses.iter().zip(rendered.iter()).enumerate() {
        let parents = match clause.parents {
            Some((p1, p2)) => format!("({p1}, {p2})"),
            None => "A".to_string(),
        };
        let taut = if clause.is_tautology() {
            "Tautology"
        } else {
            ""
        };
        let pad = " ".repeat(max_clause_len.saturating_sub(text.len()) + 1);
        let seq_str = (idx + 1).to_string();
        let seq_pad = " ".repeat(max_seq_len.saturating_sub(seq_str.len()));
        out.push_str(&format!(
            "[{seq_pad}{seq_str}] {text} {pad}{parents} {taut}\n"
        ));
    }
    out
}
