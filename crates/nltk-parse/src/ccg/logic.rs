//! Pure safe Rust lambda-calculus semantic composition and Barendregt normalization for CCG.

use std::collections::BTreeMap;

use nltk_resf_core::logic::{Expression, ReduceConfig, Variable, unique_variable};
use nltk_resf_infra::{NltkError, Result};

fn ccg_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("ccg", msg)
}

/// Canonicalize bound variables into NLTK's pedagogical pools (`x,y,z`, `P,Q,R`, `F,G`, `e`)
/// after bounded beta reduction (`Expression::simplify_with_config`).
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn barendregt_normalize(expr: &Expression, reduce_cfg: &ReduceConfig) -> Result<Expression> {
    let simplified = expr.simplify_with_config(reduce_cfg)?;
    let mut counters: BTreeMap<String, usize> = BTreeMap::new();
    normalize_inner(&simplified, &mut counters)
}

fn pool_for_base(base: &str) -> (&str, Vec<&str>) {
    match base {
        "x" | "y" | "z" | "w" => ("ind", vec!["x", "y", "z"]),
        "P" | "Q" | "R" => ("pred", vec!["P", "Q", "R"]),
        "F" | "G" | "H" => ("func", vec!["F", "G"]),
        "e" => ("event", vec!["e"]),
        other => (other, vec![other]),
    }
}

fn alpha_prefix(name: &str) -> &str {
    let end = name
        .find(|c: char| !(c.is_ascii_alphabetic() || c == '_'))
        .unwrap_or(name.len());
    if end == 0 { "v" } else { &name[..end] }
}

fn pick_fresh_binder(
    var: &Variable,
    term: &Expression,
    counters: &mut BTreeMap<String, usize>,
) -> Result<Variable> {
    let base = alpha_prefix(var.name());
    let (category, pool) = pool_for_base(base);
    let mut free_in_body = term.free();
    free_in_body.remove(var);

    let counter = counters.entry(category.to_string()).or_insert(0);
    loop {
        let idx = *counter;
        *counter += 1;
        let pool_var = pool[idx % pool.len()];
        let suffix = idx / pool.len();
        let name = if suffix > 0 {
            format!("{pool_var}{suffix}")
        } else {
            pool_var.to_string()
        };
        let cand = Variable::new(name)?;
        if !free_in_body.contains(&cand) {
            return Ok(cand);
        }
    }
}

fn normalize_inner(
    expr: &Expression,
    counters: &mut BTreeMap<String, usize>,
) -> Result<Expression> {
    match expr {
        Expression::Lambda { variable, term } => {
            let new_var = pick_fresh_binder(variable, term, counters)?;
            let converted = expr.alpha_convert(new_var)?;
            if let Expression::Lambda {
                variable: v2,
                term: t2,
            } = converted
            {
                Ok(Expression::Lambda {
                    variable: v2,
                    term: Box::new(normalize_inner(&t2, counters)?),
                })
            } else {
                Ok(converted)
            }
        }
        Expression::All { variable, term } => {
            let new_var = pick_fresh_binder(variable, term, counters)?;
            let converted = expr.alpha_convert(new_var)?;
            if let Expression::All {
                variable: v2,
                term: t2,
            } = converted
            {
                Ok(Expression::All {
                    variable: v2,
                    term: Box::new(normalize_inner(&t2, counters)?),
                })
            } else {
                Ok(converted)
            }
        }
        Expression::Exists { variable, term } => {
            let new_var = pick_fresh_binder(variable, term, counters)?;
            let converted = expr.alpha_convert(new_var)?;
            if let Expression::Exists {
                variable: v2,
                term: t2,
            } = converted
            {
                Ok(Expression::Exists {
                    variable: v2,
                    term: Box::new(normalize_inner(&t2, counters)?),
                })
            } else {
                Ok(converted)
            }
        }
        Expression::Iota { variable, term } => {
            let new_var = pick_fresh_binder(variable, term, counters)?;
            let converted = expr.alpha_convert(new_var)?;
            if let Expression::Iota {
                variable: v2,
                term: t2,
            } = converted
            {
                Ok(Expression::Iota {
                    variable: v2,
                    term: Box::new(normalize_inner(&t2, counters)?),
                })
            } else {
                Ok(converted)
            }
        }
        Expression::Application { function, argument } => Ok(Expression::Application {
            function: Box::new(normalize_inner(function, counters)?),
            argument: Box::new(normalize_inner(argument, counters)?),
        }),
        Expression::And { first, second } => Ok(Expression::And {
            first: Box::new(normalize_inner(first, counters)?),
            second: Box::new(normalize_inner(second, counters)?),
        }),
        Expression::Or { first, second } => Ok(Expression::Or {
            first: Box::new(normalize_inner(first, counters)?),
            second: Box::new(normalize_inner(second, counters)?),
        }),
        Expression::Imp { first, second } => Ok(Expression::Imp {
            first: Box::new(normalize_inner(first, counters)?),
            second: Box::new(normalize_inner(second, counters)?),
        }),
        Expression::Iff { first, second } => Ok(Expression::Iff {
            first: Box::new(normalize_inner(first, counters)?),
            second: Box::new(normalize_inner(second, counters)?),
        }),
        Expression::Negated(inner) => Ok(Expression::Negated(Box::new(normalize_inner(
            inner, counters,
        )?))),
        Expression::Equality { first, second } => Ok(Expression::Equality {
            first: Box::new(normalize_inner(first, counters)?),
            second: Box::new(normalize_inner(second, counters)?),
        }),
        other => Ok(other.clone()),
    }
}

/// Function application semantics: `function(argument)`.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn compute_function_semantics(
    function: &Expression,
    argument: &Expression,
    reduce_cfg: &ReduceConfig,
) -> Result<Expression> {
    barendregt_normalize(
        &Expression::apply(function.clone(), argument.clone()),
        reduce_cfg,
    )
}

/// Pure type-raising semantics: `\F. F(semantics)`.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn compute_type_raised_semantics(
    semantics: &Expression,
    reduce_cfg: &ReduceConfig,
) -> Result<Expression> {
    let used = semantics.variables();
    let pat = Variable::new("F")?;
    let core = unique_variable(Some(&pat), &used)?;
    let body = Expression::apply(Expression::from_variable(core.clone()), semantics.clone());
    let lam = Expression::Lambda {
        variable: core,
        term: Box::new(body),
    };
    barendregt_normalize(&lam, reduce_cfg)
}

/// Function composition semantics: `\v. function(argument(v))`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn compute_composition_semantics(
    function: &Expression,
    argument: &Expression,
    reduce_cfg: &ReduceConfig,
) -> Result<Expression> {
    let Expression::Lambda {
        variable: arg_var, ..
    } = argument
    else {
        return Err(ccg_err(format!(
            "CCG composition argument semantics `{argument}` must be a lambda expression"
        )));
    };
    let mut used = function.variables();
    used.extend(argument.variables());
    let pat = Variable::new(alpha_prefix(arg_var.name()))?;
    let fresh = unique_variable(Some(&pat), &used)?;
    let inner = Expression::apply(argument.clone(), Expression::from_variable(fresh.clone()));
    let body = Expression::apply(function.clone(), inner);
    let lam = Expression::Lambda {
        variable: fresh,
        term: Box::new(body),
    };
    barendregt_normalize(&lam, reduce_cfg)
}

/// Substitution semantics: `\x. function(x)(argument(x))`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn compute_substitution_semantics(
    function: &Expression,
    argument: &Expression,
    reduce_cfg: &ReduceConfig,
) -> Result<Expression> {
    let Expression::Lambda {
        variable: fn_var,
        term: fn_term,
    } = function
    else {
        return Err(ccg_err(format!(
            "CCG substitution functor semantics `{function}` must be a 2-argument lambda expression"
        )));
    };
    if !matches!(fn_term.as_ref(), Expression::Lambda { .. }) {
        return Err(ccg_err(format!(
            "CCG substitution functor semantics `{function}` must be a 2-argument lambda expression"
        )));
    }
    if !matches!(argument, Expression::Lambda { .. }) {
        return Err(ccg_err(format!(
            "CCG substitution argument semantics `{argument}` must be a lambda expression"
        )));
    }
    let mut used = function.variables();
    used.extend(argument.variables());
    let pat = Variable::new(alpha_prefix(fn_var.name()))?;
    let x_var = unique_variable(Some(&pat), &used)?;
    let fx = Expression::apply(function.clone(), Expression::from_variable(x_var.clone()));
    let ax = Expression::apply(argument.clone(), Expression::from_variable(x_var.clone()));
    let body = Expression::apply(fx, ax);
    let lam = Expression::Lambda {
        variable: x_var,
        term: Box::new(body),
    };
    barendregt_normalize(&lam, reduce_cfg)
}
