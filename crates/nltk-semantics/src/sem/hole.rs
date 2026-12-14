//! Hole Semantics underspecified scope plugging (Blackburn & Bos 2005).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::featstruct::{FeatKey, FeatValue};
use nltk_resf_core::logic::Expression;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_parse::parse::featurechart::FeatureParserI;
use nltk_resf_parse::parse::util::{LoadedParser, load_parser_with_finder};

use crate::limits::SemanticsLimits;
use crate::sem::skolemize::skolemize;

// DD:DQ-139 — Enforce SemanticsLimits against combinatorial plugging blow-up.
// DD:DQ-144 — Provide pure-Rust HoleSemantics and stateless hole_readings* pipelines.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Dominance constraint `(lhs <= rhs)` stating that label `lhs` must appear beneath node `rhs`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Constraint {
    /// Subordinated label expression.
    pub lhs: Expression,
    /// Dominating hole or label expression.
    pub rhs: Expression,
}

impl Constraint {
    /// Create a new dominance constraint `(lhs <= rhs)`.
    pub fn new(lhs: Expression, rhs: Expression) -> Self {
        Self { lhs, rhs }
    }
}

impl fmt::Display for Constraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} < {})", self.lhs, self.rhs)
    }
}

/// Hole Semantics underspecified representation structure (USR) and plugging solver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoleSemantics {
    holes: BTreeSet<Expression>,
    labels: BTreeSet<Expression>,
    fragments: BTreeMap<Expression, (String, Vec<Expression>)>,
    constraints: BTreeSet<Constraint>,
    top_most_labels: BTreeSet<Expression>,
    top_hole: Expression,
}

impl HoleSemantics {
    /// Decompose a Skolemized USR conjunction into holes, labels, fragments, and dominance constraints.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn new(usr: &Expression) -> Result<Self> {
        let mut holes = BTreeSet::new();
        let mut labels = BTreeSet::new();
        let mut fragments = BTreeMap::new();
        let mut constraints = BTreeSet::new();

        break_down(
            usr,
            &mut holes,
            &mut labels,
            &mut fragments,
            &mut constraints,
        )?;

        let top_most_labels = find_top_nodes(&labels, &fragments);
        let top_holes = find_top_nodes(&holes, &fragments);
        if top_holes.len() != 1 {
            return Err(sem_err(format!(
                "hole semantics USR must have a unique top hole, found {}",
                top_holes.len()
            )));
        }
        // INVARIANT: `top_holes.len() == 1` was verified immediately above.
        let top_hole = top_holes.into_iter().next().expect("unique top hole");

        Ok(Self {
            holes,
            labels,
            fragments,
            constraints,
            top_most_labels,
            top_hole,
        })
    }

    /// Return `true` if `expr` is either a hole or a label in this USR.
    pub fn is_node(&self, expr: &Expression) -> bool {
        self.labels.contains(expr) || self.holes.contains(expr)
    }

    /// Borrow the set of holes in this USR.
    pub fn holes(&self) -> &BTreeSet<Expression> {
        &self.holes
    }

    /// Borrow the set of labels in this USR.
    pub fn labels(&self) -> &BTreeSet<Expression> {
        &self.labels
    }

    /// Borrow the dominance constraints in this USR.
    pub fn constraints(&self) -> &BTreeSet<Constraint> {
        &self.constraints
    }

    /// Borrow the top-most labels available for plugging.
    pub fn top_most_labels(&self) -> &BTreeSet<Expression> {
        &self.top_most_labels
    }

    /// Borrow the unique top hole of this USR.
    pub fn top_hole(&self) -> &Expression {
        &self.top_hole
    }

    /// Compute all legal pluggings (hole -> label maps) using default [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn pluggings(&self) -> Result<Vec<BTreeMap<Expression, Expression>>> {
        self.pluggings_with_limits(&SemanticsLimits::default())
    }

    /// Compute all legal pluggings enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn pluggings_with_limits(
        &self,
        limits: &SemanticsLimits,
    ) -> Result<Vec<BTreeMap<Expression, Expression>>> {
        limits.validate()?;
        let mut record = Vec::new();
        let mut steps = 0usize;
        let queue = vec![(self.top_hole.clone(), Vec::new())];
        self.plug_nodes(
            &queue,
            &self.top_most_labels,
            &BTreeMap::new(),
            &mut record,
            &mut steps,
            limits,
        )?;
        Ok(record)
    }

    /// Build the concrete first-order [`Expression`] corresponding to a legal `plugging`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn formula_tree(&self, plugging: &BTreeMap<Expression, Expression>) -> Result<Expression> {
        self.build_formula_tree(plugging, &self.top_hole, 0)
    }

    fn plug_nodes(
        &self,
        queue: &[(Expression, Vec<Expression>)],
        potential_labels: &BTreeSet<Expression>,
        plug_acc: &BTreeMap<Expression, Expression>,
        record: &mut Vec<BTreeMap<Expression, Expression>>,
        steps: &mut usize,
        limits: &SemanticsLimits,
    ) -> Result<()> {
        *steps += 1;
        if *steps > limits.max_prover_steps() {
            return Err(sem_err(format!(
                "hole semantics plugging exceeded max_prover_steps ({})",
                limits.max_prover_steps()
            )));
        }
        let Some(((node, ancestors), rest)) = queue.split_first() else {
            return Err(sem_err("hole semantics plugging queue unexpectedly empty"));
        };
        if self.holes.contains(node) {
            self.plug_hole(
                node,
                ancestors,
                rest,
                potential_labels,
                plug_acc,
                record,
                steps,
                limits,
            )
        } else if self.labels.contains(node) {
            let Some((_, args)) = self.fragments.get(node) else {
                return Err(sem_err(format!("missing fragment for label '{node}'")));
            };
            let mut next_queue = Vec::with_capacity(args.len() + rest.len());
            for arg in args {
                if self.is_node(arg) {
                    next_queue.push((arg.clone(), ancestors.clone()));
                }
            }
            next_queue.extend_from_slice(rest);
            self.plug_nodes(
                &next_queue,
                potential_labels,
                plug_acc,
                record,
                steps,
                limits,
            )
        } else {
            Err(sem_err(format!("unknown hole semantics node '{node}'")))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plug_hole(
        &self,
        hole: &Expression,
        ancestors0: &[Expression],
        queue: &[(Expression, Vec<Expression>)],
        potential_labels0: &BTreeSet<Expression>,
        plug_acc0: &BTreeMap<Expression, Expression>,
        record: &mut Vec<BTreeMap<Expression, Expression>>,
        steps: &mut usize,
        limits: &SemanticsLimits,
    ) -> Result<()> {
        if ancestors0.contains(hole) {
            return Err(sem_err(format!(
                "cycle detected while plugging hole '{hole}'"
            )));
        }
        let mut ancestors = Vec::with_capacity(ancestors0.len() + 1);
        ancestors.push(hole.clone());
        ancestors.extend_from_slice(ancestors0);

        for label in potential_labels0 {
            if self.violates_constraints(label, &ancestors) {
                continue;
            }
            let mut plug_acc = plug_acc0.clone();
            plug_acc.insert(hole.clone(), label.clone());
            let mut potential_labels = potential_labels0.clone();
            potential_labels.remove(label);

            if potential_labels.is_empty() {
                if self.sanity_check_plugging(&plug_acc, &self.top_hole, &[]) {
                    if record.len() >= limits.max_cooper_readings() {
                        return Err(sem_err(format!(
                            "hole semantics exceeded max_cooper_readings ({})",
                            limits.max_cooper_readings()
                        )));
                    }
                    record.push(plug_acc);
                }
            } else {
                let mut next_queue = queue.to_vec();
                next_queue.push((label.clone(), ancestors.clone()));
                self.plug_nodes(
                    &next_queue,
                    &potential_labels,
                    &plug_acc,
                    record,
                    steps,
                    limits,
                )?;
            }
        }
        Ok(())
    }

    fn violates_constraints(&self, label: &Expression, ancestors: &[Expression]) -> bool {
        for c in &self.constraints {
            if &c.lhs == label && !ancestors.contains(&c.rhs) {
                return true;
            }
        }
        false
    }

    fn sanity_check_plugging(
        &self,
        plugging: &BTreeMap<Expression, Expression>,
        node: &Expression,
        ancestors: &[Expression],
    ) -> bool {
        let (label, next_ancestors) = if self.holes.contains(node) {
            let Some(lbl) = plugging.get(node) else {
                return false;
            };
            let mut anc = Vec::with_capacity(ancestors.len() + 1);
            anc.push(node.clone());
            anc.extend_from_slice(ancestors);
            (lbl, anc)
        } else {
            (node, ancestors.to_vec())
        };
        if !self.labels.contains(label) {
            return false;
        }
        for c in &self.constraints {
            if &c.lhs == label && !next_ancestors.contains(&c.rhs) {
                return false;
            }
        }
        let Some((_, args)) = self.fragments.get(label) else {
            return false;
        };
        let mut child_anc = Vec::with_capacity(next_ancestors.len() + 1);
        child_anc.push(label.clone());
        child_anc.extend_from_slice(&next_ancestors);
        for arg in args {
            if self.is_node(arg) && !self.sanity_check_plugging(plugging, arg, &child_anc) {
                return false;
            }
        }
        true
    }

    fn build_formula_tree(
        &self,
        plugging: &BTreeMap<Expression, Expression>,
        node: &Expression,
        depth: usize,
    ) -> Result<Expression> {
        if depth > 512 {
            return Err(sem_err(
                "cycle or excessive depth in hole semantics plugging",
            ));
        }
        if let Some(plugged) = plugging.get(node) {
            return self.build_formula_tree(plugging, plugged, depth + 1);
        }
        if let Some((pred_name, args)) = self.fragments.get(node) {
            let mut children = Vec::with_capacity(args.len());
            for arg in args {
                children.push(self.build_formula_tree(plugging, arg, depth + 1)?);
            }
            return combine_fragment(pred_name, children);
        }
        Ok(node.clone())
    }
}

fn combine_fragment(pred_name: &str, mut children: Vec<Expression>) -> Result<Expression> {
    match pred_name {
        "ALL" => {
            if children.len() != 2 {
                return Err(sem_err("ALL fragment requires 2 arguments"));
            }
            let body = children.pop().ok_or_else(|| sem_err("missing ALL body"))?;
            let var_expr = children
                .pop()
                .ok_or_else(|| sem_err("missing ALL variable"))?;
            let Some(var) = var_expr.as_variable() else {
                return Err(sem_err(format!("ALL variable '{var_expr}' is not atomic")));
            };
            Ok(Expression::All {
                variable: var.clone(),
                term: Box::new(body),
            })
        }
        "EXISTS" => {
            if children.len() != 2 {
                return Err(sem_err("EXISTS fragment requires 2 arguments"));
            }
            let body = children
                .pop()
                .ok_or_else(|| sem_err("missing EXISTS body"))?;
            let var_expr = children
                .pop()
                .ok_or_else(|| sem_err("missing EXISTS variable"))?;
            let Some(var) = var_expr.as_variable() else {
                return Err(sem_err(format!(
                    "EXISTS variable '{var_expr}' is not atomic"
                )));
            };
            Ok(Expression::Exists {
                variable: var.clone(),
                term: Box::new(body),
            })
        }
        "NOT" => {
            if children.len() != 1 {
                return Err(sem_err("NOT fragment requires 1 argument"));
            }
            let term = children.pop().ok_or_else(|| sem_err("missing NOT term"))?;
            Ok(Expression::Negated(Box::new(term)))
        }
        "AND" => fold_binary(children, |a, b| Expression::And {
            first: Box::new(a),
            second: Box::new(b),
        }),
        "OR" => fold_binary(children, |a, b| Expression::Or {
            first: Box::new(a),
            second: Box::new(b),
        }),
        "IMP" => fold_binary(children, |a, b| Expression::Imp {
            first: Box::new(a),
            second: Box::new(b),
        }),
        "IFF" => fold_binary(children, |a, b| Expression::Iff {
            first: Box::new(a),
            second: Box::new(b),
        }),
        "PRED" => fold_binary(children, Expression::apply),
        other => Err(sem_err(format!(
            "unsupported hole semantics fragment predicate '{other}'"
        ))),
    }
}

fn fold_binary<F>(children: Vec<Expression>, f: F) -> Result<Expression>
where
    F: Fn(Expression, Expression) -> Expression,
{
    let mut iter = children.into_iter();
    let Some(first) = iter.next() else {
        return Err(sem_err("hole semantics fragment has no arguments"));
    };
    Ok(iter.fold(first, f))
}

fn break_down(
    usr: &Expression,
    holes: &mut BTreeSet<Expression>,
    labels: &mut BTreeSet<Expression>,
    fragments: &mut BTreeMap<Expression, (String, Vec<Expression>)>,
    constraints: &mut BTreeSet<Constraint>,
) -> Result<()> {
    match usr {
        Expression::And { first, second } => {
            break_down(first, holes, labels, fragments, constraints)?;
            break_down(second, holes, labels, fragments, constraints)
        }
        Expression::Application { .. } => {
            let (func, args) = usr.uncurry();
            let Some(var) = func.as_variable() else {
                return Err(sem_err(format!(
                    "expected named predicate in hole semantics USR, found '{func}'"
                )));
            };
            match var.name() {
                "LEQ" => {
                    if args.len() != 2 {
                        return Err(sem_err("LEQ constraint requires 2 arguments"));
                    }
                    constraints.insert(Constraint::new(args[0].clone(), args[1].clone()));
                }
                "HOLE" => {
                    if args.len() != 1 {
                        return Err(sem_err("HOLE declaration requires 1 argument"));
                    }
                    holes.insert(args[0].clone());
                }
                "LABEL" => {
                    if args.len() != 1 {
                        return Err(sem_err("LABEL declaration requires 1 argument"));
                    }
                    labels.insert(args[0].clone());
                }
                name => {
                    if args.is_empty() {
                        return Err(sem_err(format!(
                            "hole semantics fragment '{name}' requires at least a label argument"
                        )));
                    }
                    let label = args[0].clone();
                    if fragments.contains_key(&label) {
                        return Err(sem_err(format!(
                            "duplicate fragment for hole semantics label '{label}'"
                        )));
                    }
                    let rest = args[1..].iter().map(|e| (*e).clone()).collect();
                    fragments.insert(label, (name.to_string(), rest));
                }
            }
            Ok(())
        }
        other => Err(sem_err(format!(
            "unexpected expression in hole semantics USR: '{other}'"
        ))),
    }
}

fn find_top_nodes(
    nodes: &BTreeSet<Expression>,
    fragments: &BTreeMap<Expression, (String, Vec<Expression>)>,
) -> BTreeSet<Expression> {
    let mut top = nodes.clone();
    for (_, args) in fragments.values() {
        for arg in args {
            top.remove(arg);
        }
    }
    top
}

/// Compute all Hole Semantics FOL readings for `sentence` using a pre-loaded [`FeatureParserI`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn hole_readings_with_parser<P: FeatureParserI + ?Sized>(
    sentence: &str,
    parser: &P,
) -> Result<Vec<Expression>> {
    hole_readings_with_parser_and_limits(sentence, parser, &SemanticsLimits::default())
}

/// Compute all Hole Semantics FOL readings with explicit [`SemanticsLimits`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn hole_readings_with_parser_and_limits<P: FeatureParserI + ?Sized>(
    sentence: &str,
    parser: &P,
    limits: &SemanticsLimits,
) -> Result<Vec<Expression>> {
    let tokens: Vec<&str> = sentence.split_whitespace().collect();
    let trees = parser.parse(&tokens)?;
    let mut all_readings = Vec::new();
    for tree in trees {
        let Some(FeatValue::Expression(raw_sem)) = tree.label().get(&FeatKey::name("SEM")) else {
            return Err(sem_err("parse tree root is missing 'SEM' feature"));
        };
        let mut sem = raw_sem.simplify()?;
        while let Expression::Lambda { term, .. } = sem {
            sem = *term;
        }
        let skolemized = skolemize(&sem)?;
        let hole_sem = HoleSemantics::new(&skolemized)?;
        let pluggings = hole_sem.pluggings_with_limits(limits)?;
        for plugging in pluggings {
            all_readings.push(hole_sem.formula_tree(&plugging)?);
        }
    }
    Ok(all_readings)
}

/// Compute Hole Semantics FOL readings by loading `grammar_resource` (e.g.
/// `"grammars/sample_grammars/hole.fcfg"`) through an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn hole_readings_with_finder(
    sentence: &str,
    grammar_resource: &str,
    finder: &DataFinder,
) -> Result<Vec<Expression>> {
    let loaded = load_parser_with_finder(finder, grammar_resource)?;
    match loaded {
        LoadedParser::Fcfg(parser) => hole_readings_with_parser(sentence, &parser),
        _ => Err(sem_err(format!(
            "resource '{grammar_resource}' is not a feature grammar (.fcfg)"
        ))),
    }
}

/// Compute Hole Semantics FOL readings via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn hole_readings(sentence: &str, grammar_resource: Option<&str>) -> Result<Vec<Expression>> {
    let finder = DataFinder::from_env();
    let resource = grammar_resource.unwrap_or("grammars/sample_grammars/hole.fcfg");
    hole_readings_with_finder(sentence, resource, &finder)
}
