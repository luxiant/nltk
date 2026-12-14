//! Nonmonotonic reasoning prover decorators (`ClosedDomainProver`, `UniqueNamesProver`,
//! `ClosedWorldProver`) wrapping any `Arc<dyn Prover>` without external `Prover9` subprocesses.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use nltk_resf_core::logic::{Expression, Variable, unique_variable};
use nltk_resf_infra::{NltkError, Result};

use crate::inference::api::{ProofResult, Prover};
use crate::sem::skolemize::collect_all_vars;

// DD:DQ-139 — Eliminate global counters and use deterministic BTreeMap/BTreeSet domain closure.
// DD:DQ-147 — Implement ClosedDomainProver, UniqueNamesProver, and ClosedWorldProver over Arc<dyn Prover>.

fn inf_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("inference", msg)
}

/// Extract the deterministic set of logical constants occurring across `goal` and `assumptions`.
pub fn get_domain(goal: Option<&Expression>, assumptions: &[Expression]) -> BTreeSet<Variable> {
    let mut domain = BTreeSet::new();
    for a in assumptions {
        domain.extend(a.constants());
    }
    if let Some(g) = goal {
        domain.extend(g.constants());
    }
    domain
}

/// Prover decorator enforcing the closed-domain assumption by expanding quantifiers over
/// the finite set of constants appearing in the problem.
#[derive(Clone)]
pub struct ClosedDomainProver {
    inner: Arc<dyn Prover>,
}

impl fmt::Debug for ClosedDomainProver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClosedDomainProver").finish()
    }
}

impl ClosedDomainProver {
    /// Wrap `inner` in a [`ClosedDomainProver`] decorator.
    pub fn new(inner: Arc<dyn Prover>) -> Self {
        Self { inner }
    }

    /// Expand all quantifiers in `assumptions` over `get_domain(goal, assumptions)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn transform_assumptions(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<Vec<Expression>> {
        let domain = get_domain(goal, assumptions);
        let mut out = Vec::with_capacity(assumptions.len());
        for a in assumptions {
            out.push(replace_quants(a, &domain)?);
        }
        Ok(out)
    }

    /// Expand all quantifiers in `goal` over `get_domain(goal, assumptions)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn transform_goal(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<Option<Expression>> {
        let domain = get_domain(goal, assumptions);
        match goal {
            Some(g) => Ok(Some(replace_quants(g, &domain)?)),
            None => Ok(None),
        }
    }
}

impl Prover for ClosedDomainProver {
    fn prove_with_trace(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<ProofResult> {
        let new_goal = self.transform_goal(goal, assumptions)?;
        let new_assumptions = self.transform_assumptions(goal, assumptions)?;
        self.inner
            .prove_with_trace(new_goal.as_ref(), &new_assumptions)
    }
}

fn replace_quants(expr: &Expression, domain: &BTreeSet<Variable>) -> Result<Expression> {
    if domain.is_empty() {
        return Ok(expr.clone());
    }
    match expr {
        Expression::All { variable, term } => {
            let mut conjuncts = Vec::with_capacity(domain.len());
            for d in domain {
                let inst =
                    term.replace(variable, &Expression::from_variable(d.clone()), false, true)?;
                conjuncts.push(replace_quants(&inst, domain)?);
            }
            fold_and(conjuncts)
        }
        Expression::Exists { variable, term } => {
            let mut disjuncts = Vec::with_capacity(domain.len());
            for d in domain {
                let inst =
                    term.replace(variable, &Expression::from_variable(d.clone()), false, true)?;
                disjuncts.push(replace_quants(&inst, domain)?);
            }
            fold_or(disjuncts)
        }
        Expression::And { first, second } => Ok(Expression::And {
            first: Box::new(replace_quants(first, domain)?),
            second: Box::new(replace_quants(second, domain)?),
        }),
        Expression::Or { first, second } => Ok(Expression::Or {
            first: Box::new(replace_quants(first, domain)?),
            second: Box::new(replace_quants(second, domain)?),
        }),
        Expression::Imp { first, second } => Ok(Expression::Imp {
            first: Box::new(replace_quants(first, domain)?),
            second: Box::new(replace_quants(second, domain)?),
        }),
        Expression::Iff { first, second } => Ok(Expression::Iff {
            first: Box::new(replace_quants(first, domain)?),
            second: Box::new(replace_quants(second, domain)?),
        }),
        Expression::Negated(term) => {
            Ok(Expression::Negated(Box::new(replace_quants(term, domain)?)))
        }
        _ => Ok(expr.clone()),
    }
}

fn fold_and(items: Vec<Expression>) -> Result<Expression> {
    let mut iter = items.into_iter();
    let Some(first) = iter.next() else {
        return Err(inf_err("cannot fold empty conjunction"));
    };
    Ok(iter.fold(first, |acc, next| Expression::And {
        first: Box::new(acc),
        second: Box::new(next),
    }))
}

fn fold_or(items: Vec<Expression>) -> Result<Expression> {
    let mut iter = items.into_iter();
    let Some(first) = iter.next() else {
        return Err(inf_err("cannot fold empty disjunction"));
    };
    Ok(iter.fold(first, |acc, next| Expression::Or {
        first: Box::new(acc),
        second: Box::new(next),
    }))
}

/// Prover decorator enforcing the unique-names assumption (`-(a = b)` whenever `a = b`
/// cannot be proved from `assumptions` by the wrapped prover).
#[derive(Clone)]
pub struct UniqueNamesProver {
    inner: Arc<dyn Prover>,
}

impl fmt::Debug for UniqueNamesProver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UniqueNamesProver").finish()
    }
}

impl UniqueNamesProver {
    /// Wrap `inner` in a [`UniqueNamesProver`] decorator.
    pub fn new(inner: Arc<dyn Prover>) -> Self {
        Self { inner }
    }

    /// Return `assumptions` augmented with `-(a = b)` for all domain constant pairs not
    /// provably equal under `self.inner`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn transform_assumptions(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<Vec<Expression>> {
        let domain: Vec<Variable> = get_domain(goal, assumptions).into_iter().collect();
        let mut eq_classes: Vec<BTreeSet<Variable>> = Vec::new();

        for a in assumptions {
            if let Expression::Equality { first, second } = a
                && let (Some(av), Some(bv)) = (first.as_variable(), second.as_variable())
            {
                merge_eq_class(&mut eq_classes, av, bv);
            }
        }

        let mut new_assumptions = assumptions.to_vec();
        for i in 0..domain.len() {
            for j in (i + 1)..domain.len() {
                let a = &domain[i];
                let b = &domain[j];
                if in_same_eq_class(&eq_classes, a, b) {
                    continue;
                }
                let eq_expr = Expression::Equality {
                    first: Box::new(Expression::from_variable(a.clone())),
                    second: Box::new(Expression::from_variable(b.clone())),
                };
                if self.inner.prove(Some(&eq_expr), assumptions)? {
                    merge_eq_class(&mut eq_classes, a, b);
                } else {
                    new_assumptions.push(Expression::Negated(Box::new(eq_expr)));
                }
            }
        }
        Ok(new_assumptions)
    }
}

impl Prover for UniqueNamesProver {
    fn prove_with_trace(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<ProofResult> {
        let augmented = self.transform_assumptions(goal, assumptions)?;
        self.inner.prove_with_trace(goal, &augmented)
    }
}

fn find_eq_class(classes: &[BTreeSet<Variable>], v: &Variable) -> Option<usize> {
    classes.iter().position(|c| c.contains(v))
}

fn in_same_eq_class(classes: &[BTreeSet<Variable>], a: &Variable, b: &Variable) -> bool {
    matches!(
        (find_eq_class(classes, a), find_eq_class(classes, b)),
        (Some(i), Some(j)) if i == j
    )
}

fn merge_eq_class(classes: &mut Vec<BTreeSet<Variable>>, a: &Variable, b: &Variable) {
    match (find_eq_class(classes, a), find_eq_class(classes, b)) {
        (Some(i), Some(j)) if i == j => {}
        (Some(i), Some(j)) => {
            let (keep, drop_idx) = if i < j { (i, j) } else { (j, i) };
            let dropped = classes.remove(drop_idx);
            classes[keep].extend(dropped);
        }
        (Some(i), None) => {
            classes[i].insert(b.clone());
        }
        (None, Some(j)) => {
            classes[j].insert(a.clone());
        }
        (None, None) => {
            let mut set = BTreeSet::new();
            set.insert(a.clone());
            set.insert(b.clone());
            classes.push(set);
        }
    }
}

#[derive(Debug, Clone, Default)]
struct PredHolder {
    signatures: Vec<Vec<Expression>>,
    properties: Vec<(Vec<Variable>, Expression)>,
    signature_len: Option<usize>,
}

impl PredHolder {
    fn validate_len(&mut self, len: usize) -> Result<()> {
        match self.signature_len {
            None => {
                self.signature_len = Some(len);
                Ok(())
            }
            Some(expected) if expected == len => Ok(()),
            Some(expected) => Err(inf_err(format!(
                "predicate signature lengths do not match ({expected} vs {len})"
            ))),
        }
    }

    fn append_sig(&mut self, sig: Vec<Expression>) -> Result<()> {
        self.validate_len(sig.len())?;
        self.signatures.push(sig);
        Ok(())
    }

    fn append_prop(&mut self, sig: Vec<Variable>, antecedent: Expression) -> Result<()> {
        self.validate_len(sig.len())?;
        self.properties.push((sig, antecedent));
        Ok(())
    }
}

/// Prover decorator enforcing the closed-world assumption via predicate completion axioms.
#[derive(Clone)]
pub struct ClosedWorldProver {
    inner: Arc<dyn Prover>,
}

impl fmt::Debug for ClosedWorldProver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClosedWorldProver").finish()
    }
}

impl ClosedWorldProver {
    /// Wrap `inner` in a [`ClosedWorldProver`] decorator.
    pub fn new(inner: Arc<dyn Prover>) -> Self {
        Self { inner }
    }

    /// Return `assumptions` augmented with predicate completion axioms.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn transform_assumptions(&self, assumptions: &[Expression]) -> Result<Vec<Expression>> {
        let mut used_vars = BTreeSet::new();
        for a in assumptions {
            collect_all_vars(a, &mut used_vars);
        }

        let mut predicates: BTreeMap<Expression, PredHolder> = BTreeMap::new();
        for a in assumptions {
            map_predicates(a, &mut predicates)?;
        }

        let mut new_assumptions = assumptions.to_vec();
        for (pred, holder) in predicates {
            let Some(sig_len) = holder.signature_len else {
                continue;
            };
            let mut new_sig = Vec::with_capacity(sig_len);
            for _ in 0..sig_len {
                let v = unique_variable(None, &used_vars)?;
                used_vars.insert(v.clone());
                new_sig.push(v);
            }
            let new_sig_exprs: Vec<Expression> = new_sig
                .iter()
                .map(|v| Expression::from_variable(v.clone()))
                .collect();

            let mut disjuncts = Vec::new();
            for sig in &holder.signatures {
                let eqs: Vec<Expression> = new_sig_exprs
                    .iter()
                    .zip(sig.iter())
                    .map(|(v1, v2)| Expression::Equality {
                        first: Box::new(v1.clone()),
                        second: Box::new(v2.clone()),
                    })
                    .collect();
                disjuncts.push(fold_and(eqs)?);
            }
            for (prop_vars, prop_expr) in &holder.properties {
                let mut replaced = prop_expr.clone();
                for (target_expr, orig_var) in new_sig_exprs.iter().zip(prop_vars.iter()) {
                    replaced = replaced.replace(orig_var, target_expr, false, true)?;
                }
                disjuncts.push(replaced);
            }

            let mut antecedent = pred;
            for v_expr in &new_sig_exprs {
                antecedent = Expression::apply(antecedent, v_expr.clone());
            }

            let mut body = if disjuncts.is_empty() {
                Expression::Negated(Box::new(antecedent))
            } else {
                Expression::Imp {
                    first: Box::new(antecedent),
                    second: Box::new(fold_or(disjuncts)?),
                }
            };
            for var in new_sig.into_iter().rev() {
                body = Expression::All {
                    variable: var,
                    term: Box::new(body),
                };
            }
            new_assumptions.push(body);
        }

        Ok(new_assumptions)
    }
}

impl Prover for ClosedWorldProver {
    fn prove_with_trace(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<ProofResult> {
        let completed = self.transform_assumptions(assumptions)?;
        self.inner.prove_with_trace(goal, &completed)
    }
}

fn map_predicates(
    expr: &Expression,
    pred_map: &mut BTreeMap<Expression, PredHolder>,
) -> Result<()> {
    match expr {
        Expression::Application { .. } => {
            let (func, args) = expr.uncurry();
            if func.is_variable_expr() {
                let sig: Vec<Expression> = args.into_iter().cloned().collect();
                pred_map.entry(func.clone()).or_default().append_sig(sig)?;
            }
        }
        Expression::And { first, second } => {
            map_predicates(first, pred_map)?;
            map_predicates(second, pred_map)?;
        }
        Expression::All { variable, term } => {
            let mut sig = vec![variable.clone()];
            let mut cur = term.as_ref();
            while let Expression::All {
                variable: next_v,
                term: next_t,
            } = cur
            {
                sig.push(next_v.clone());
                cur = next_t.as_ref();
            }
            if let Expression::Imp { first, second } = cur
                && matches!(first.as_ref(), Expression::Application { .. })
                && matches!(second.as_ref(), Expression::Application { .. })
            {
                let (func1, args1) = first.uncurry();
                let (func2, args2) = second.uncurry();
                if func1.is_variable_expr() && func2.is_variable_expr() {
                    let vars1: Option<Vec<Variable>> =
                        args1.iter().map(|a| a.as_variable().cloned()).collect();
                    let vars2: Option<Vec<Variable>> =
                        args2.iter().map(|a| a.as_variable().cloned()).collect();
                    if vars1.as_ref() == Some(&sig) && vars2.as_ref() == Some(&sig) {
                        pred_map
                            .entry(func2.clone())
                            .or_default()
                            .append_prop(sig.clone(), first.as_ref().clone())?;
                        pred_map
                            .entry(func1.clone())
                            .or_default()
                            .validate_len(sig.len())?;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
