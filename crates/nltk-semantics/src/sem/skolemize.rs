//! First-order logic Skolemization and conjunctive normal form (CNF) conversion
//! without process-global mutable counters.

use std::collections::BTreeSet;

use nltk_resf_core::logic::{DEFAULT_MAX_EXPR_NODES, Expression, Variable, unique_variable};
use nltk_resf_infra::{NltkError, Result};

// DD:DQ-139 — Eliminate global mutable counters in Skolemization using deterministic local BTreeSet tracking.
// DD:DQ-144 — Provide pure first-order Skolemization and CNF distribution for ResolutionProver and HoleSemantics.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Collect all variable and constant identifiers occurring anywhere in `expr`.
pub(crate) fn collect_all_vars(expr: &Expression, out: &mut BTreeSet<Variable>) {
    match expr {
        Expression::IndividualVariable(v)
        | Expression::EventVariable(v)
        | Expression::FunctionVariable(v)
        | Expression::Constant(v) => {
            out.insert(v.clone());
        }
        Expression::Application { function, argument } => {
            collect_all_vars(function, out);
            collect_all_vars(argument, out);
        }
        Expression::Lambda { variable, term }
        | Expression::Exists { variable, term }
        | Expression::All { variable, term }
        | Expression::Iota { variable, term } => {
            out.insert(variable.clone());
            collect_all_vars(term, out);
        }
        Expression::Negated(term) => collect_all_vars(term, out),
        Expression::And { first, second }
        | Expression::Or { first, second }
        | Expression::Imp { first, second }
        | Expression::Iff { first, second }
        | Expression::Equality { first, second } => {
            collect_all_vars(first, out);
            collect_all_vars(second, out);
        }
        _ => {}
    }
}

/// Construct a fresh Skolem function application `F<n>(u1, ..., uk)` over `univ_scope`,
/// updating `used_vars` deterministically.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn skolem_function(
    univ_scope: &BTreeSet<Variable>,
    used_vars: &mut BTreeSet<Variable>,
) -> Result<Expression> {
    let func_pattern = Variable::new("F")?;
    let skolem_var = unique_variable(Some(&func_pattern), used_vars)?;
    used_vars.insert(skolem_var.clone());
    let mut expr = Expression::from_variable(skolem_var);
    for v in univ_scope {
        expr = Expression::apply(expr, Expression::from_variable(v.clone()));
    }
    Ok(expr)
}

/// Skolemize `expression` and convert it into conjunctive normal form (CNF).
///
/// Uses deterministic local variable tracking (no process-global counter) and guards CNF
/// distribution against exponential AST blow-up.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn skolemize(expression: &Expression) -> Result<Expression> {
    skolemize_with_max_nodes(expression, DEFAULT_MAX_EXPR_NODES)
}

/// Skolemize `expression` into CNF with an explicit maximum AST node budget.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn skolemize_with_max_nodes(expression: &Expression, max_nodes: usize) -> Result<Expression> {
    if max_nodes == 0 {
        return Err(NltkError::invalid_argument(
            "max_nodes",
            "must be at least 1",
        ));
    }
    let mut used = BTreeSet::new();
    collect_all_vars(expression, &mut used);
    let univ_scope = BTreeSet::new();
    skolemize_inner(expression, &univ_scope, &mut used, max_nodes)
}

fn skolemize_inner(
    expression: &Expression,
    univ_scope: &BTreeSet<Variable>,
    used_vars: &mut BTreeSet<Variable>,
    max_nodes: usize,
) -> Result<Expression> {
    match expression {
        Expression::All { variable, term } => {
            let mut next_univ = univ_scope.clone();
            next_univ.insert(variable.clone());
            used_vars.insert(variable.clone());
            let inner = skolemize_inner(term, &next_univ, used_vars, max_nodes)?;
            let fresh = unique_variable(Some(variable), used_vars)?;
            used_vars.insert(fresh.clone());
            inner.replace(variable, &Expression::from_variable(fresh), false, true)
        }
        Expression::And { first, second } => {
            let a = skolemize_inner(first, univ_scope, used_vars, max_nodes)?;
            let b = skolemize_inner(second, univ_scope, used_vars, max_nodes)?;
            Ok(Expression::And {
                first: Box::new(a),
                second: Box::new(b),
            })
        }
        Expression::Or { first, second } => {
            let a = skolemize_inner(first, univ_scope, used_vars, max_nodes)?;
            let b = skolemize_inner(second, univ_scope, used_vars, max_nodes)?;
            to_cnf(a, b, max_nodes)
        }
        Expression::Imp { first, second } => {
            let neg_first = Expression::Negated(first.clone());
            let a = skolemize_inner(&neg_first, univ_scope, used_vars, max_nodes)?;
            let b = skolemize_inner(second, univ_scope, used_vars, max_nodes)?;
            to_cnf(a, b, max_nodes)
        }
        Expression::Iff { first, second } => {
            let neg_first = Expression::Negated(first.clone());
            let neg_second = Expression::Negated(second.clone());
            let a1 = skolemize_inner(&neg_first, univ_scope, used_vars, max_nodes)?;
            let b1 = skolemize_inner(second, univ_scope, used_vars, max_nodes)?;
            let lhs = to_cnf(a1, b1, max_nodes)?;

            let a2 = skolemize_inner(first, univ_scope, used_vars, max_nodes)?;
            let b2 = skolemize_inner(&neg_second, univ_scope, used_vars, max_nodes)?;
            let rhs = to_cnf(a2, b2, max_nodes)?;

            let combined = Expression::And {
                first: Box::new(lhs),
                second: Box::new(rhs),
            };
            if combined.node_count() > max_nodes {
                return Err(sem_err(format!(
                    "skolemize CNF conversion exceeded max_nodes ({max_nodes})"
                )));
            }
            Ok(combined)
        }
        Expression::Exists { variable, term } => {
            used_vars.insert(variable.clone());
            let inner = skolemize_inner(term, univ_scope, used_vars, max_nodes)?;
            let replacement = if univ_scope.is_empty() {
                let fresh = unique_variable(Some(variable), used_vars)?;
                used_vars.insert(fresh.clone());
                Expression::from_variable(fresh)
            } else {
                skolem_function(univ_scope, used_vars)?
            };
            inner.replace(variable, &replacement, false, true)
        }
        Expression::Negated(negated) => match negated.as_ref() {
            Expression::All { variable, term } => {
                used_vars.insert(variable.clone());
                let neg_term = Expression::Negated(term.clone());
                let inner = skolemize_inner(&neg_term, univ_scope, used_vars, max_nodes)?;
                let replacement = if univ_scope.is_empty() {
                    let fresh = unique_variable(Some(variable), used_vars)?;
                    used_vars.insert(fresh.clone());
                    Expression::from_variable(fresh)
                } else {
                    skolem_function(univ_scope, used_vars)?
                };
                inner.replace(variable, &replacement, false, true)
            }
            Expression::Exists { variable, term } => {
                let mut next_univ = univ_scope.clone();
                next_univ.insert(variable.clone());
                used_vars.insert(variable.clone());
                let neg_term = Expression::Negated(term.clone());
                let inner = skolemize_inner(&neg_term, &next_univ, used_vars, max_nodes)?;
                let fresh = unique_variable(Some(variable), used_vars)?;
                used_vars.insert(fresh.clone());
                inner.replace(variable, &Expression::from_variable(fresh), false, true)
            }
            Expression::And { first, second } => {
                let neg_first = Expression::Negated(first.clone());
                let neg_second = Expression::Negated(second.clone());
                let a = skolemize_inner(&neg_first, univ_scope, used_vars, max_nodes)?;
                let b = skolemize_inner(&neg_second, univ_scope, used_vars, max_nodes)?;
                to_cnf(a, b, max_nodes)
            }
            Expression::Or { first, second } => {
                let neg_first = Expression::Negated(first.clone());
                let neg_second = Expression::Negated(second.clone());
                let a = skolemize_inner(&neg_first, univ_scope, used_vars, max_nodes)?;
                let b = skolemize_inner(&neg_second, univ_scope, used_vars, max_nodes)?;
                Ok(Expression::And {
                    first: Box::new(a),
                    second: Box::new(b),
                })
            }
            Expression::Imp { first, second } => {
                let neg_second = Expression::Negated(second.clone());
                let a = skolemize_inner(first, univ_scope, used_vars, max_nodes)?;
                let b = skolemize_inner(&neg_second, univ_scope, used_vars, max_nodes)?;
                Ok(Expression::And {
                    first: Box::new(a),
                    second: Box::new(b),
                })
            }
            Expression::Iff { first, second } => {
                let neg_first = Expression::Negated(first.clone());
                let neg_second = Expression::Negated(second.clone());
                let a1 = skolemize_inner(&neg_first, univ_scope, used_vars, max_nodes)?;
                let b1 = skolemize_inner(&neg_second, univ_scope, used_vars, max_nodes)?;
                let lhs = to_cnf(a1, b1, max_nodes)?;

                let a2 = skolemize_inner(first, univ_scope, used_vars, max_nodes)?;
                let b2 = skolemize_inner(second, univ_scope, used_vars, max_nodes)?;
                let rhs = to_cnf(a2, b2, max_nodes)?;

                let combined = Expression::And {
                    first: Box::new(lhs),
                    second: Box::new(rhs),
                };
                if combined.node_count() > max_nodes {
                    return Err(sem_err(format!(
                        "skolemize CNF conversion exceeded max_nodes ({max_nodes})"
                    )));
                }
                Ok(combined)
            }
            Expression::Negated(inner) => skolemize_inner(inner, univ_scope, used_vars, max_nodes),
            Expression::Equality { .. }
            | Expression::Application { .. }
            | Expression::FunctionVariable(_)
            | Expression::Constant(_) => Ok(expression.clone()),
            _ => Err(sem_err(format!("'{expression}' cannot be skolemized"))),
        },
        Expression::Equality { .. }
        | Expression::Application { .. }
        | Expression::FunctionVariable(_)
        | Expression::Constant(_) => Ok(expression.clone()),
        _ => Err(sem_err(format!("'{expression}' cannot be skolemized"))),
    }
}

/// Distribute disjunction `first | second` over conjunctions to produce conjunctive normal form.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn to_cnf(first: Expression, second: Expression, max_nodes: usize) -> Result<Expression> {
    if first.node_count().saturating_add(second.node_count()) > max_nodes {
        return Err(sem_err(format!(
            "CNF distribution exceeded max_nodes ({max_nodes})"
        )));
    }
    match (first, second) {
        (
            Expression::And {
                first: f1,
                second: f2,
            },
            s,
        ) => {
            let lhs = to_cnf(*f1, s.clone(), max_nodes)?;
            let rhs = to_cnf(*f2, s, max_nodes)?;
            Ok(Expression::And {
                first: Box::new(lhs),
                second: Box::new(rhs),
            })
        }
        (
            f,
            Expression::And {
                first: s1,
                second: s2,
            },
        ) => {
            let lhs = to_cnf(f.clone(), *s1, max_nodes)?;
            let rhs = to_cnf(f, *s2, max_nodes)?;
            Ok(Expression::And {
                first: Box::new(lhs),
                second: Box::new(rhs),
            })
        }
        (f, s) => Ok(Expression::Or {
            first: Box::new(f),
            second: Box::new(s),
        }),
    }
}
