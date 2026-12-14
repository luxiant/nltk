//! Glue Semantics (`GlueFormula`, `GlueDict`, `Glue`, `DrtGlueFormula`, `DrtGlue`) over
//! linear logic and `DependencyGraph` without external `MaltParser` or `Prover9` subprocesses.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use nltk_resf_core::dependency::{DependencyGraph, DependencyNode};
use nltk_resf_core::logic::{Expression, Variable};
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};

use crate::inference::api::Prover;
use crate::inference::tableau::TableauProver;
use crate::limits::SemanticsLimits;
use crate::sem::drt::DrtExpression;
use crate::sem::lfg::make_label;
use crate::sem::linearlogic::{BindingDict, LinearLogicExpression, LinearLogicParser};

// DD:DQ-139 — Enforce SemanticsLimits::max_glue_premises, max_prover_steps, and max_agenda_size.
// DD:DQ-143 — Implement GlueFormula, GlueDict, Glue, and DrtGlue over DependencyGraph without MaltParser/Prover9 (O-1).

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

const OPTIONAL_RELATIONSHIPS: &[&str] = &["nmod", "vmod", "punct"];

fn spec_semtype(word_lower: &str) -> &'static str {
    match word_lower {
        "a" | "an" => "ex_quant",
        "every" => "univ_quant",
        "the" => "def_art",
        "no" => "no_quant",
        _ => "ex_quant",
    }
}

/// Paired first-order logic meaning term, linear logic glue term, and consumed premise indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlueFormula {
    /// First-order semantic meaning expression.
    pub meaning: Expression,
    /// Linear logic glue expression.
    pub glue: LinearLogicExpression,
    /// Premise indices combined to produce this formula.
    pub indices: BTreeSet<usize>,
    /// Optional lexical word label for diagnostics.
    pub word: Option<String>,
}

impl GlueFormula {
    /// Create a [`GlueFormula`] from parsed meaning, glue expression, and index set.
    pub fn new(meaning: Expression, glue: LinearLogicExpression, indices: BTreeSet<usize>) -> Self {
        Self {
            meaning,
            glue,
            indices,
            word: None,
        }
    }

    /// Parse `meaning` (FOL) and `glue` (linear logic) from strings with optional `indices`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_strings(
        meaning: &str,
        glue: &str,
        indices: Option<BTreeSet<usize>>,
    ) -> Result<Self> {
        let meaning_expr = Expression::from_string(meaning)?;
        let glue_expr = LinearLogicParser::new().parse(glue)?;
        Ok(Self::new(
            meaning_expr,
            glue_expr,
            indices.unwrap_or_default(),
        ))
    }

    /// Apply this [`GlueFormula`] to `arg` via linear modus ponens and lambda application.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn applyto(&self, arg: &Self) -> Result<Self> {
        if !self.indices.is_disjoint(&arg.indices) {
            return Err(sem_err(format!(
                "cannot apply '{self}' to '{arg}': premise indices are not disjoint"
            )));
        }
        let return_indices: BTreeSet<usize> = self.indices.union(&arg.indices).copied().collect();
        let return_glue = self.glue.applyto(&arg.glue, Some(&arg.indices))?;

        let mut arg_meaning = arg.meaning.clone();
        if !return_indices.is_empty()
            && let LinearLogicExpression::Imp { antecedent, .. } = self.glue.simplify(None)?
        {
            for &dep in antecedent.dependencies().iter().rev() {
                let var = Variable::new(format!("v{dep}"))?;
                arg_meaning = Expression::Lambda {
                    variable: var,
                    term: Box::new(arg_meaning),
                };
            }
        }
        let return_meaning = Expression::apply(self.meaning.clone(), arg_meaning);
        Ok(Self::new(return_meaning, return_glue, return_indices))
    }

    /// Abstract `other` (which must have an atomic variable meaning) out of `self`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn lambda_abstract(&self, other: &Self) -> Result<Self> {
        let Some(var) = other.meaning.as_variable() else {
            return Err(sem_err(format!(
                "GlueFormula::lambda_abstract requires atomic variable meaning, found '{}'",
                other.meaning
            )));
        };
        Ok(Self::new(
            Expression::Lambda {
                variable: var.clone(),
                term: Box::new(self.meaning.clone()),
            },
            LinearLogicExpression::imp(other.glue.clone(), self.glue.clone()),
            BTreeSet::new(),
        ))
    }

    /// Compile this formula into linear premises using Iddo Lev's compilation algorithm.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn compile(&self, counter: &mut usize) -> Result<Vec<Self>> {
        let simp_glue = self.glue.simplify(None)?;
        let (compiled_glue, new_entries) = simp_glue.compile_pos(counter)?;
        let mut out = Vec::with_capacity(new_entries.len() + 1);
        for (var_name, ll_expr, fresh_idx) in new_entries {
            let mut idx_set = BTreeSet::new();
            idx_set.insert(fresh_idx);
            let var = Variable::new(var_name)?;
            out.push(Self::new(Expression::from_variable(var), ll_expr, idx_set));
        }
        *counter += 1;
        let mut own_idx = BTreeSet::new();
        own_idx.insert(*counter);
        out.push(Self::new(self.meaning.clone(), compiled_glue, own_idx));
        Ok(out)
    }

    /// Simplify both the FOL meaning term and the linear logic glue term.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn simplify(&self) -> Result<Self> {
        Ok(Self {
            meaning: self.meaning.simplify()?,
            glue: self.glue.simplify(None)?,
            indices: self.indices.clone(),
            word: self.word.clone(),
        })
    }
}

impl fmt::Display for GlueFormula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} : {}", self.meaning, self.glue)?;
        if !self.indices.is_empty() {
            let idxs: Vec<String> = self.indices.iter().map(ToString::to_string).collect();
            write!(f, " : {{{}}}", idxs.join(", "))?;
        }
        Ok(())
    }
}

/// Paired DRT meaning term, linear logic glue term, and consumed premise indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrtGlueFormula {
    /// Discourse Representation Theory meaning expression.
    pub meaning: DrtExpression,
    /// Linear logic glue expression.
    pub glue: LinearLogicExpression,
    /// Premise indices combined to produce this formula.
    pub indices: BTreeSet<usize>,
    /// Optional lexical word label.
    pub word: Option<String>,
}

impl DrtGlueFormula {
    /// Create a [`DrtGlueFormula`] from parsed DRT meaning, linear logic glue, and index set.
    pub fn new(
        meaning: DrtExpression,
        glue: LinearLogicExpression,
        indices: BTreeSet<usize>,
    ) -> Self {
        Self {
            meaning,
            glue,
            indices,
            word: None,
        }
    }

    /// Parse `meaning` (DRT) and `glue` (linear logic) from strings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_strings(
        meaning: &str,
        glue: &str,
        indices: Option<BTreeSet<usize>>,
    ) -> Result<Self> {
        let meaning_expr = DrtExpression::from_string(meaning)?;
        let glue_expr = LinearLogicParser::new().parse(glue)?;
        Ok(Self::new(
            meaning_expr,
            glue_expr,
            indices.unwrap_or_default(),
        ))
    }

    /// Apply this [`DrtGlueFormula`] to `arg`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn applyto(&self, arg: &Self) -> Result<Self> {
        if !self.indices.is_disjoint(&arg.indices) {
            return Err(sem_err(format!(
                "cannot apply '{self}' to '{arg}': premise indices are not disjoint"
            )));
        }
        let return_indices: BTreeSet<usize> = self.indices.union(&arg.indices).copied().collect();
        let return_glue = self.glue.applyto(&arg.glue, Some(&arg.indices))?;

        let mut arg_meaning = arg.meaning.clone();
        if !return_indices.is_empty()
            && let LinearLogicExpression::Imp { antecedent, .. } = self.glue.simplify(None)?
        {
            for &dep in antecedent.dependencies().iter().rev() {
                let var = Variable::new(format!("v{dep}"))?;
                arg_meaning = DrtExpression::Lambda {
                    variable: var,
                    term: Box::new(arg_meaning),
                };
            }
        }
        let return_meaning = DrtExpression::apply(self.meaning.clone(), arg_meaning);
        Ok(Self::new(return_meaning, return_glue, return_indices))
    }

    /// Compile this DRT Glue formula into linear premises.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn compile(&self, counter: &mut usize) -> Result<Vec<Self>> {
        let simp_glue = self.glue.simplify(None)?;
        let (compiled_glue, new_entries) = simp_glue.compile_pos(counter)?;
        let mut out = Vec::with_capacity(new_entries.len() + 1);
        for (var_name, ll_expr, fresh_idx) in new_entries {
            let mut idx_set = BTreeSet::new();
            idx_set.insert(fresh_idx);
            let var = Variable::new(var_name)?;
            out.push(Self::new(
                DrtExpression::from_variable(var),
                ll_expr,
                idx_set,
            ));
        }
        *counter += 1;
        let mut own_idx = BTreeSet::new();
        own_idx.insert(*counter);
        out.push(Self::new(self.meaning.clone(), compiled_glue, own_idx));
        Ok(out)
    }

    /// Simplify both the DRT meaning term and the linear logic glue term.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn simplify(&self) -> Result<Self> {
        Ok(Self {
            meaning: self.meaning.simplify()?,
            glue: self.glue.simplify(None)?,
            indices: self.indices.clone(),
            word: self.word.clone(),
        })
    }
}

impl fmt::Display for DrtGlueFormula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} : {}", self.meaning, self.glue)?;
        if !self.indices.is_empty() {
            let idxs: Vec<String> = self.indices.iter().map(ToString::to_string).collect();
            write!(f, " : {{{}}}", idxs.join(", "))?;
        }
        Ok(())
    }
}

type FormulaTemplateList = Vec<(String, String)>;
type RelOptionMap = BTreeMap<Option<BTreeSet<String>>, FormulaTemplateList>;

/// Lexicon mapping semantic types and dependency relation sets to raw `(meaning, glue)` templates
/// loaded from `.semtype` files.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GlueDict {
    entries: BTreeMap<String, RelOptionMap>,
}

impl GlueDict {
    /// Parse a `.semtype` lexicon string into a [`GlueDict`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_string(contents: &str) -> Result<Self> {
        let mut dict = Self::default();
        for (line_idx, raw_line) in contents.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.splitn(3, " : ").collect();
            let mut glue_formulas: Vec<(String, String)> = Vec::new();
            let mut relationships: Option<BTreeSet<String>> = None;

            if parts.len() > 1 {
                let formula_part = parts[1];
                let mut paren_count = 0usize;
                let mut tuple_start = 0usize;
                let mut tuple_comma: Option<usize> = None;
                for (i, ch) in formula_part.char_indices() {
                    match ch {
                        '(' => {
                            if paren_count == 0 {
                                tuple_start = i + 1;
                                tuple_comma = None;
                            }
                            paren_count += 1;
                        }
                        ')' => {
                            if paren_count == 0 {
                                return Err(sem_err(format!(
                                    "unmatched ')' in .semtype line {}: {line}",
                                    line_idx + 1
                                )));
                            }
                            paren_count -= 1;
                            if paren_count == 0 {
                                let Some(comma_idx) = tuple_comma else {
                                    return Err(sem_err(format!(
                                        "missing ',' in glue formula tuple on line {}: {line}",
                                        line_idx + 1
                                    )));
                                };
                                let meaning_term =
                                    formula_part[tuple_start..comma_idx].trim().to_string();
                                let glue_term = formula_part[comma_idx + 1..i].trim().to_string();
                                glue_formulas.push((meaning_term, glue_term));
                            }
                        }
                        ',' if paren_count == 1 && tuple_comma.is_none() => {
                            tuple_comma = Some(i);
                        }
                        '#' => {
                            if paren_count != 0 {
                                return Err(sem_err(format!(
                                    "formula syntax is incorrect on .semtype line {}: {line}",
                                    line_idx + 1
                                )));
                            }
                            break;
                        }
                        _ => {}
                    }
                }
                if paren_count != 0 {
                    return Err(sem_err(format!(
                        "unclosed '(' on .semtype line {}: {line}",
                        line_idx + 1
                    )));
                }
            }

            if parts.len() > 2 {
                let rel_part = parts[2];
                let rel_before_comment = rel_part.split('#').next().unwrap_or(rel_part);
                if let (Some(start), Some(end)) =
                    (rel_before_comment.find('['), rel_before_comment.find(']'))
                    && start < end
                {
                    let inner = rel_before_comment[start + 1..end].trim();
                    let mut set = BTreeSet::new();
                    if !inner.is_empty() {
                        for r in inner.split(',') {
                            let trimmed = r.trim().to_lowercase();
                            if !trimmed.is_empty() {
                                set.insert(trimmed);
                            }
                        }
                    }
                    relationships = Some(set);
                }
            }

            let head_part = parts[0].trim();
            let (sem, supertype) = if let (Some(l), Some(r)) =
                (head_part.find('('), head_part.find(')'))
                && l < r
            {
                (
                    head_part[..l].trim().to_string(),
                    Some(head_part[l + 1..r].trim().to_string()),
                )
            } else {
                (head_part.to_string(), None)
            };

            if relationships.is_none() {
                if let Some(ref sup) = supertype {
                    let parent_entries = dict.entries.get(sup).cloned().unwrap_or_default();
                    let target = dict.entries.entry(sem).or_default();
                    for (rel_key, parent_formulas) in parent_entries {
                        let entry = target.entry(rel_key).or_default();
                        entry.extend(parent_formulas);
                        entry.extend(glue_formulas.clone());
                    }
                } else {
                    let target = dict.entries.entry(sem).or_default();
                    target.entry(None).or_default().extend(glue_formulas);
                }
            } else {
                let rel_key = relationships;
                let parent_formulas = supertype
                    .as_ref()
                    .and_then(|sup| dict.entries.get(sup))
                    .and_then(|m| m.get(&rel_key))
                    .cloned()
                    .unwrap_or_default();
                let target = dict.entries.entry(sem).or_default();
                let entry = target.entry(rel_key).or_default();
                entry.extend(parent_formulas);
                entry.extend(glue_formulas);
            }
        }
        Ok(dict)
    }

    /// Load a `.semtype` resource through an explicit [`DataFinder`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn load_with_finder(finder: &DataFinder, resource: &str) -> Result<Self> {
        let contents = finder.load_text(resource)?;
        Self::from_string(&contents)
    }

    /// Load a `.semtype` resource via [`DataFinder::from_env`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn load(resource: &str) -> Result<Self> {
        let finder = DataFinder::from_env();
        Self::load_with_finder(&finder, resource)
    }

    /// Return the number of semantic type keys in this lexicon.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if the lexicon is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return `true` if `semtype` is present in this lexicon.
    pub fn contains_key(&self, semtype: &str) -> bool {
        self.entries.contains_key(semtype)
    }

    /// Convert a [`DependencyGraph`] into a list of FOL [`GlueFormula`] entries.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_glueformula_list(&self, depgraph: &DependencyGraph) -> Result<Vec<GlueFormula>> {
        let mut graph = depgraph.clone();
        let root_addr = resolve_depgraph_root(&graph)?;
        let mut counter = 0usize;
        let mut visited = BTreeSet::new();
        self.collect_fol_formulas(root_addr, &mut graph, &mut counter, &mut visited)
    }

    /// Convert a [`DependencyGraph`] into a list of DRT [`DrtGlueFormula`] entries.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_drt_glueformula_list(
        &self,
        depgraph: &DependencyGraph,
    ) -> Result<Vec<DrtGlueFormula>> {
        let mut graph = depgraph.clone();
        let root_addr = resolve_depgraph_root(&graph)?;
        let mut counter = 0usize;
        let mut visited = BTreeSet::new();
        self.collect_drt_formulas(root_addr, &mut graph, &mut counter, &mut visited)
    }

    fn collect_fol_formulas(
        &self,
        addr: usize,
        graph: &mut DependencyGraph,
        counter: &mut usize,
        visited: &mut BTreeSet<usize>,
    ) -> Result<Vec<GlueFormula>> {
        if !visited.insert(addr) {
            return Err(sem_err(format!(
                "cycle detected in DependencyGraph at node address {addr}"
            )));
        }
        let mut out = self.lookup_fol(addr, graph, counter)?;
        let dep_addrs = node_dep_addresses(graph, addr);
        for dep_addr in dep_addrs {
            out.extend(self.collect_fol_formulas(dep_addr, graph, counter, visited)?);
        }
        Ok(out)
    }

    fn collect_drt_formulas(
        &self,
        addr: usize,
        graph: &mut DependencyGraph,
        counter: &mut usize,
        visited: &mut BTreeSet<usize>,
    ) -> Result<Vec<DrtGlueFormula>> {
        if !visited.insert(addr) {
            return Err(sem_err(format!(
                "cycle detected in DependencyGraph at node address {addr}"
            )));
        }
        let mut out = self.lookup_drt(addr, graph, counter)?;
        let dep_addrs = node_dep_addresses(graph, addr);
        for dep_addr in dep_addrs {
            out.extend(self.collect_drt_formulas(dep_addr, graph, counter, visited)?);
        }
        Ok(out)
    }

    fn lookup_templates(
        &self,
        addr: usize,
        graph: &mut DependencyGraph,
    ) -> Result<Option<(String, FormulaTemplateList)>> {
        let Some(node) = graph.get_by_address(addr).cloned() else {
            return Err(sem_err(format!("missing DependencyGraph node {addr}")));
        };
        let semtype_names = get_semtypes(&node);
        let mut matched_map = None;
        for name in &semtype_names {
            if let Some(map) = self.entries.get(name) {
                matched_map = Some(map);
                break;
            }
        }
        let Some(semtype_map) = matched_map else {
            return Ok(None);
        };

        add_missing_dependencies(&node, graph)?;
        let Some(updated_node) = graph.get_by_address(addr) else {
            return Err(sem_err(format!("missing DependencyGraph node {addr}")));
        };
        let Some(templates) = lookup_semtype_option(semtype_map, updated_node, graph) else {
            return Err(sem_err(format!(
                "no GlueDict entry for '{}' with tag '{}' and rel '{}'",
                updated_node.word.as_deref().unwrap_or(""),
                updated_node.tag.as_deref().unwrap_or(""),
                updated_node.rel.as_deref().unwrap_or(""),
            )));
        };
        let word = updated_node.word.clone().unwrap_or_default();
        Ok(Some((word, templates.clone())))
    }

    fn lookup_fol(
        &self,
        addr: usize,
        graph: &mut DependencyGraph,
        counter: &mut usize,
    ) -> Result<Vec<GlueFormula>> {
        let Some((word, templates)) = self.lookup_templates(addr, graph)? else {
            return Ok(Vec::new());
        };
        let Some(node) = graph.get_by_address(addr).cloned() else {
            return Err(sem_err(format!("missing DependencyGraph node {addr}")));
        };
        let mut formulas = Vec::with_capacity(templates.len());
        for (meaning_tmpl, glue_tmpl) in templates {
            let meaning_str = instantiate_meaning_template(&meaning_tmpl, &word);
            let mut gf = GlueFormula::from_strings(&meaning_str, &glue_tmpl, None)?;
            gf.word = if formulas.is_empty() {
                Some(word.clone())
            } else {
                Some(format!("{word}{}", formulas.len() + 1))
            };
            *counter += 1;
            gf.glue = initialize_labels(&gf.glue, &node, graph, *counter)?;
            formulas.push(gf);
        }
        Ok(formulas)
    }

    fn lookup_drt(
        &self,
        addr: usize,
        graph: &mut DependencyGraph,
        counter: &mut usize,
    ) -> Result<Vec<DrtGlueFormula>> {
        let Some((word, templates)) = self.lookup_templates(addr, graph)? else {
            return Ok(Vec::new());
        };
        let Some(node) = graph.get_by_address(addr).cloned() else {
            return Err(sem_err(format!("missing DependencyGraph node {addr}")));
        };
        let mut formulas = Vec::with_capacity(templates.len());
        for (meaning_tmpl, glue_tmpl) in templates {
            let meaning_str = instantiate_meaning_template(&meaning_tmpl, &word);
            let mut gf = DrtGlueFormula::from_strings(&meaning_str, &glue_tmpl, None)?;
            gf.word = if formulas.is_empty() {
                Some(word.clone())
            } else {
                Some(format!("{word}{}", formulas.len() + 1))
            };
            *counter += 1;
            gf.glue = initialize_labels(&gf.glue, &node, graph, *counter)?;
            formulas.push(gf);
        }
        Ok(formulas)
    }
}

fn resolve_depgraph_root(graph: &DependencyGraph) -> Result<usize> {
    if let Some(root_addr) = graph.root_address() {
        return Ok(root_addr);
    }
    if let Some(top) = graph.get_by_address(0)
        && let Some(first) = top.deps.values().flat_map(|v| v.iter().copied()).next()
    {
        return Ok(first);
    }
    Err(sem_err("DependencyGraph has no root node"))
}

fn node_dep_addresses(graph: &DependencyGraph, addr: usize) -> Vec<usize> {
    graph
        .get_by_address(addr)
        .map(|n| n.deps.values().flat_map(|v| v.iter().copied()).collect())
        .unwrap_or_default()
}

fn get_semtypes(node: &DependencyNode) -> Vec<String> {
    let rel = node.rel.as_deref().unwrap_or("").to_lowercase();
    let word = node.word.as_deref().unwrap_or("").to_lowercase();
    let tag = node.tag.clone().unwrap_or_default();

    if rel == "spec" {
        vec![spec_semtype(&word).to_string()]
    } else if rel == "nmod" || rel == "vmod" {
        vec![tag, rel]
    } else {
        vec![tag]
    }
}

fn add_missing_dependencies(node: &DependencyNode, graph: &mut DependencyGraph) -> Result<()> {
    let rel = node.rel.as_deref().unwrap_or("").to_lowercase();
    if rel == "main"
        && let Some(head_addr) = node.head
        && let Some(head_node) = graph.get_by_address(head_addr).cloned()
    {
        let subj = lookup_unique("subj", &head_node, graph)?;
        let subj_addr = subj.address;
        graph.add_arc(node.address, subj_addr)?;
    }
    Ok(())
}

fn lookup_semtype_option<'a>(
    semtype: &'a BTreeMap<Option<BTreeSet<String>>, Vec<(String, String)>>,
    node: &DependencyNode,
    graph: &DependencyGraph,
) -> Option<&'a Vec<(String, String)>> {
    let mut relationships = BTreeSet::new();
    for &dep_addr in node.deps.values().flat_map(|v| v.iter()) {
        if let Some(dep_node) = graph.get_by_address(dep_addr) {
            let rel_lower = dep_node.rel.as_deref().unwrap_or("").to_lowercase();
            if !OPTIONAL_RELATIONSHIPS.contains(&rel_lower.as_str()) {
                relationships.insert(rel_lower);
            }
        }
    }

    if let Some(exact) = semtype.get(&Some(relationships.clone())) {
        return Some(exact);
    }

    let mut best_match: Option<&BTreeSet<String>> = None;
    for key in semtype.keys().flatten() {
        if key.is_subset(&relationships) && key != &relationships {
            let is_better = match best_match {
                None => !key.is_empty(),
                Some(prev) => key.len() > prev.len(),
            };
            if is_better {
                best_match = Some(key);
            }
        }
    }

    if let Some(best) = best_match {
        return semtype.get(&Some(best.clone()));
    }
    semtype.get(&None)
}

fn instantiate_meaning_template(generic: &str, word: &str) -> String {
    let clean = word.replace('.', "");
    generic.replace("<word>", &clean)
}

fn initialize_labels(
    expr: &LinearLogicExpression,
    node: &DependencyNode,
    graph: &DependencyGraph,
    unique_index: usize,
) -> Result<LinearLogicExpression> {
    match expr {
        LinearLogicExpression::Constant { name, .. }
        | LinearLogicExpression::Variable { name, .. } => {
            let resolved = find_label_name(&name.to_lowercase(), node, graph, unique_index)?;
            Ok(LinearLogicExpression::atomic(resolved))
        }
        LinearLogicExpression::Imp {
            antecedent,
            consequent,
        } => Ok(LinearLogicExpression::imp(
            initialize_labels(antecedent, node, graph, unique_index)?,
            initialize_labels(consequent, node, graph, unique_index)?,
        )),
        LinearLogicExpression::Application { .. } => {
            let simp = expr.simplify(None)?;
            initialize_labels(&simp, node, graph, unique_index)
        }
    }
}

fn find_label_name(
    name: &str,
    node: &DependencyNode,
    graph: &DependencyGraph,
    unique_index: usize,
) -> Result<String> {
    if let Some((before_dot, after_dot)) = name.split_once('.') {
        if before_dot == "super" {
            let Some(head_addr) = node.head else {
                return Err(sem_err(format!(
                    "node '{}' has no head for 'super.{after_dot}'",
                    node.word.as_deref().unwrap_or("")
                )));
            };
            let Some(head_node) = graph.get_by_address(head_addr) else {
                return Err(sem_err(format!(
                    "missing head node {head_addr} in DependencyGraph"
                )));
            };
            find_label_name(after_dot, head_node, graph, unique_index)
        } else {
            let target = lookup_unique(before_dot, node, graph)?;
            find_label_name(after_dot, target, graph, unique_index)
        }
    } else {
        let lbl = make_label(node.address);
        match name {
            "f" => Ok(lbl),
            "v" => Ok(format!("{lbl}v")),
            "r" => Ok(format!("{lbl}r")),
            "super" => {
                let Some(head_addr) = node.head else {
                    return Err(sem_err(format!(
                        "node '{}' has no head for 'super'",
                        node.word.as_deref().unwrap_or("")
                    )));
                };
                let Some(head_node) = graph.get_by_address(head_addr) else {
                    return Err(sem_err(format!(
                        "missing head node {head_addr} in DependencyGraph"
                    )));
                };
                Ok(make_label(head_node.address))
            }
            "var" => Ok(format!("{}{unique_index}", lbl.to_uppercase())),
            "a" => {
                let dep = lookup_unique("conja", node, graph)?;
                Ok(make_label(dep.address))
            }
            "b" => {
                let dep = lookup_unique("conjb", node, graph)?;
                Ok(make_label(dep.address))
            }
            other => {
                let dep = lookup_unique(other, node, graph)?;
                Ok(make_label(dep.address))
            }
        }
    }
}

fn lookup_unique<'a>(
    rel: &str,
    node: &DependencyNode,
    graph: &'a DependencyGraph,
) -> Result<&'a DependencyNode> {
    let mut found = Vec::new();
    for &dep_addr in node.deps.values().flat_map(|v| v.iter()) {
        if let Some(dep_node) = graph.get_by_address(dep_addr)
            && dep_node
                .rel
                .as_deref()
                .is_some_and(|r| r.eq_ignore_ascii_case(rel))
        {
            found.push(dep_node);
        }
    }
    match found.len() {
        0 => Err(sem_err(format!(
            "'{}' does not contain a dependency feature '{rel}'",
            node.word.as_deref().unwrap_or("")
        ))),
        1 => Ok(found[0]),
        _ => Err(sem_err(format!(
            "'{}' should only have one dependency feature '{rel}'",
            node.word.as_deref().unwrap_or("")
        ))),
    }
}

/// First-order Glue Semantics driver composing [`DependencyGraph`] analyses into FOL readings.
#[derive(Clone)]
pub struct Glue {
    glue_dict: GlueDict,
    remove_duplicates: bool,
    prover: Option<Arc<dyn Prover>>,
    limits: SemanticsLimits,
}

impl fmt::Debug for Glue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Glue")
            .field("glue_dict_len", &self.glue_dict.len())
            .field("remove_duplicates", &self.remove_duplicates)
            .field("has_custom_prover", &self.prover.is_some())
            .field("limits", &self.limits)
            .finish()
    }
}

impl Glue {
    /// Create a [`Glue`] driver from a pre-loaded [`GlueDict`].
    pub fn new(glue_dict: GlueDict) -> Self {
        Self {
            glue_dict,
            remove_duplicates: false,
            prover: None,
            limits: SemanticsLimits::default(),
        }
    }

    /// Create a [`Glue`] driver by parsing a `.semtype` string.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_semtype_str(semtype_contents: &str) -> Result<Self> {
        Ok(Self::new(GlueDict::from_string(semtype_contents)?))
    }

    /// Load a [`Glue`] driver from a `.semtype` resource via an explicit [`DataFinder`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn load_with_finder(finder: &DataFinder, semtype_resource: &str) -> Result<Self> {
        Ok(Self::new(GlueDict::load_with_finder(
            finder,
            semtype_resource,
        )?))
    }

    /// Enable or disable logical-equivalence deduplication of derived readings.
    pub fn with_remove_duplicates(mut self, remove_duplicates: bool) -> Self {
        self.remove_duplicates = remove_duplicates;
        self
    }

    /// Inject a custom [`Prover`] for `remove_duplicates` equivalence checks (defaults to
    /// [`TableauProver`] when `None`).
    pub fn with_prover(mut self, prover: Arc<dyn Prover>) -> Self {
        self.prover = Some(prover);
        self
    }

    /// Configure explicit [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(mut self, limits: SemanticsLimits) -> Result<Self> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Borrow the underlying [`GlueDict`].
    pub fn glue_dict(&self) -> &GlueDict {
        &self.glue_dict
    }

    /// Borrow the configured [`SemanticsLimits`].
    pub fn limits(&self) -> &SemanticsLimits {
        &self.limits
    }

    /// Extract uncompiled [`GlueFormula`] entries from a [`DependencyGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn depgraph_to_glue(&self, depgraph: &DependencyGraph) -> Result<Vec<GlueFormula>> {
        self.glue_dict.to_glueformula_list(depgraph)
    }

    /// Compile a [`GlueFormula`] list into indexed linear logic premises.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn gfl_to_compiled(&self, gfl: &[GlueFormula]) -> Result<Vec<GlueFormula>> {
        let mut counter = 0usize;
        let mut out = Vec::new();
        for gf in gfl {
            out.extend(gf.compile(&mut counter)?);
            if out.len() > self.limits.max_glue_premises() {
                return Err(sem_err(format!(
                    "compiled Glue premises ({}) exceed max_glue_premises ({})",
                    out.len(),
                    self.limits.max_glue_premises()
                )));
            }
        }
        Ok(out)
    }

    /// Derive all complete FOL readings from a compiled Glue `agenda`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn get_readings(&self, mut agenda: Vec<GlueFormula>) -> Result<Vec<Expression>> {
        self.limits.validate()?;
        let agenda_length = agenda.len();
        if agenda_length > self.limits.max_glue_premises() {
            return Err(sem_err(format!(
                "Glue agenda length ({agenda_length}) exceeds max_glue_premises ({})",
                self.limits.max_glue_premises()
            )));
        }

        let mut atomics: BTreeMap<LinearLogicExpression, Vec<GlueFormula>> = BTreeMap::new();
        let mut nonatomics: BTreeMap<LinearLogicExpression, Vec<GlueFormula>> = BTreeMap::new();
        let mut steps = 0usize;

        while let Some(cur) = agenda.pop() {
            steps += 1;
            if steps > self.limits.max_prover_steps() {
                return Err(sem_err(format!(
                    "Glue derivation exceeded max_prover_steps ({})",
                    self.limits.max_prover_steps()
                )));
            }
            let glue_simp = cur.glue.simplify(None)?;
            if let LinearLogicExpression::Imp { antecedent, .. } = &glue_simp {
                let bindings = match &cur.glue {
                    LinearLogicExpression::Application { bindings, .. } => bindings.clone(),
                    _ => BindingDict::new(),
                };
                for (key, list) in &atomics {
                    if antecedent.unify(key, &bindings).is_ok() {
                        for atomic in list {
                            if cur.indices.is_disjoint(&atomic.indices)
                                && let Ok(derived) = cur.applyto(atomic)
                            {
                                if agenda.len() >= self.limits.max_agenda_size() {
                                    return Err(sem_err(format!(
                                        "Glue agenda exceeded max_agenda_size ({})",
                                        self.limits.max_agenda_size()
                                    )));
                                }
                                agenda.push(derived);
                            }
                        }
                    }
                }
                nonatomics
                    .entry(antecedent.as_ref().clone())
                    .or_default()
                    .push(cur);
            } else {
                for (key, list) in &nonatomics {
                    for nonatomic in list {
                        let bindings = match &nonatomic.glue {
                            LinearLogicExpression::Application { bindings, .. } => bindings.clone(),
                            _ => BindingDict::new(),
                        };
                        if glue_simp.unify(key, &bindings).is_ok()
                            && cur.indices.is_disjoint(&nonatomic.indices)
                            && let Ok(derived) = nonatomic.applyto(&cur)
                        {
                            if agenda.len() >= self.limits.max_agenda_size() {
                                return Err(sem_err(format!(
                                    "Glue agenda exceeded max_agenda_size ({})",
                                    self.limits.max_agenda_size()
                                )));
                            }
                            agenda.push(derived);
                        }
                    }
                }
                atomics.entry(glue_simp).or_default().push(cur);
            }
        }

        let mut readings = Vec::new();
        for list in atomics.values().chain(nonatomics.values()) {
            for gf in list {
                if gf.indices.len() == agenda_length {
                    self.add_fol_reading(gf.meaning.simplify()?, &mut readings)?;
                }
            }
        }
        Ok(readings)
    }

    /// Derive FOL readings directly from a [`DependencyGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn depgraph_to_meaning(&self, depgraph: &DependencyGraph) -> Result<Vec<Expression>> {
        let gfl = self.depgraph_to_glue(depgraph)?;
        let compiled = self.gfl_to_compiled(&gfl)?;
        self.get_readings(compiled)
    }

    /// Derive FOL readings for `sentence` using a caller-supplied dependency parser closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse_to_meaning_with<F>(
        &self,
        sentence: &[&str],
        dep_parse: F,
    ) -> Result<Vec<Expression>>
    where
        F: Fn(&[&str]) -> Result<Vec<DependencyGraph>>,
    {
        let depgraphs = dep_parse(sentence)?;
        let mut all = Vec::new();
        for dg in &depgraphs {
            all.extend(self.depgraph_to_meaning(dg)?);
        }
        Ok(all)
    }

    fn add_fol_reading(&self, candidate: Expression, readings: &mut Vec<Expression>) -> Result<()> {
        if self.remove_duplicates {
            let fallback;
            let prover: &dyn Prover = match &self.prover {
                Some(p) => p.as_ref(),
                None => {
                    fallback = TableauProver::with_limits(self.limits)?;
                    &fallback
                }
            };
            for existing in readings.iter() {
                let iff = Expression::Iff {
                    first: Box::new(existing.clone()),
                    second: Box::new(candidate.clone()),
                };
                if let Ok(true) = prover.prove(Some(&iff), &[]) {
                    return Ok(());
                }
            }
        }
        readings.push(candidate);
        Ok(())
    }
}

/// DRT Glue Semantics driver composing [`DependencyGraph`] analyses into [`DrtExpression`] readings.
#[derive(Clone)]
pub struct DrtGlue {
    glue_dict: GlueDict,
    remove_duplicates: bool,
    prover: Option<Arc<dyn Prover>>,
    limits: SemanticsLimits,
}

impl fmt::Debug for DrtGlue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DrtGlue")
            .field("glue_dict_len", &self.glue_dict.len())
            .field("remove_duplicates", &self.remove_duplicates)
            .field("has_custom_prover", &self.prover.is_some())
            .field("limits", &self.limits)
            .finish()
    }
}

impl DrtGlue {
    /// Create a [`DrtGlue`] driver from a pre-loaded [`GlueDict`].
    pub fn new(glue_dict: GlueDict) -> Self {
        Self {
            glue_dict,
            remove_duplicates: false,
            prover: None,
            limits: SemanticsLimits::default(),
        }
    }

    /// Create a [`DrtGlue`] driver by parsing a `.semtype` string.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_semtype_str(semtype_contents: &str) -> Result<Self> {
        Ok(Self::new(GlueDict::from_string(semtype_contents)?))
    }

    /// Load a [`DrtGlue`] driver from a `.semtype` resource via an explicit [`DataFinder`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn load_with_finder(finder: &DataFinder, semtype_resource: &str) -> Result<Self> {
        Ok(Self::new(GlueDict::load_with_finder(
            finder,
            semtype_resource,
        )?))
    }

    /// Enable or disable logical-equivalence deduplication of derived DRT readings.
    pub fn with_remove_duplicates(mut self, remove_duplicates: bool) -> Self {
        self.remove_duplicates = remove_duplicates;
        self
    }

    /// Inject a custom [`Prover`] for `remove_duplicates` equivalence checks.
    pub fn with_prover(mut self, prover: Arc<dyn Prover>) -> Self {
        self.prover = Some(prover);
        self
    }

    /// Configure explicit [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(mut self, limits: SemanticsLimits) -> Result<Self> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Borrow the underlying [`GlueDict`].
    pub fn glue_dict(&self) -> &GlueDict {
        &self.glue_dict
    }

    /// Extract uncompiled [`DrtGlueFormula`] entries from a [`DependencyGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn depgraph_to_glue(&self, depgraph: &DependencyGraph) -> Result<Vec<DrtGlueFormula>> {
        self.glue_dict.to_drt_glueformula_list(depgraph)
    }

    /// Compile a [`DrtGlueFormula`] list into indexed linear logic premises.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn gfl_to_compiled(&self, gfl: &[DrtGlueFormula]) -> Result<Vec<DrtGlueFormula>> {
        let mut counter = 0usize;
        let mut out = Vec::new();
        for gf in gfl {
            out.extend(gf.compile(&mut counter)?);
            if out.len() > self.limits.max_glue_premises() {
                return Err(sem_err(format!(
                    "compiled DRT Glue premises ({}) exceed max_glue_premises ({})",
                    out.len(),
                    self.limits.max_glue_premises()
                )));
            }
        }
        Ok(out)
    }

    /// Derive all complete DRT readings from a compiled `agenda`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn get_readings(&self, mut agenda: Vec<DrtGlueFormula>) -> Result<Vec<DrtExpression>> {
        self.limits.validate()?;
        let agenda_length = agenda.len();
        if agenda_length > self.limits.max_glue_premises() {
            return Err(sem_err(format!(
                "DRT Glue agenda length ({agenda_length}) exceeds max_glue_premises ({})",
                self.limits.max_glue_premises()
            )));
        }

        let mut atomics: BTreeMap<LinearLogicExpression, Vec<DrtGlueFormula>> = BTreeMap::new();
        let mut nonatomics: BTreeMap<LinearLogicExpression, Vec<DrtGlueFormula>> = BTreeMap::new();
        let mut steps = 0usize;

        while let Some(cur) = agenda.pop() {
            steps += 1;
            if steps > self.limits.max_prover_steps() {
                return Err(sem_err(format!(
                    "DRT Glue derivation exceeded max_prover_steps ({})",
                    self.limits.max_prover_steps()
                )));
            }
            let glue_simp = cur.glue.simplify(None)?;
            if let LinearLogicExpression::Imp { antecedent, .. } = &glue_simp {
                let bindings = match &cur.glue {
                    LinearLogicExpression::Application { bindings, .. } => bindings.clone(),
                    _ => BindingDict::new(),
                };
                for (key, list) in &atomics {
                    if antecedent.unify(key, &bindings).is_ok() {
                        for atomic in list {
                            if cur.indices.is_disjoint(&atomic.indices)
                                && let Ok(derived) = cur.applyto(atomic)
                            {
                                if agenda.len() >= self.limits.max_agenda_size() {
                                    return Err(sem_err(format!(
                                        "DRT Glue agenda exceeded max_agenda_size ({})",
                                        self.limits.max_agenda_size()
                                    )));
                                }
                                agenda.push(derived);
                            }
                        }
                    }
                }
                nonatomics
                    .entry(antecedent.as_ref().clone())
                    .or_default()
                    .push(cur);
            } else {
                for (key, list) in &nonatomics {
                    for nonatomic in list {
                        let bindings = match &nonatomic.glue {
                            LinearLogicExpression::Application { bindings, .. } => bindings.clone(),
                            _ => BindingDict::new(),
                        };
                        if glue_simp.unify(key, &bindings).is_ok()
                            && cur.indices.is_disjoint(&nonatomic.indices)
                            && let Ok(derived) = nonatomic.applyto(&cur)
                        {
                            if agenda.len() >= self.limits.max_agenda_size() {
                                return Err(sem_err(format!(
                                    "DRT Glue agenda exceeded max_agenda_size ({})",
                                    self.limits.max_agenda_size()
                                )));
                            }
                            agenda.push(derived);
                        }
                    }
                }
                atomics.entry(glue_simp).or_default().push(cur);
            }
        }

        let mut readings = Vec::new();
        for list in atomics.values().chain(nonatomics.values()) {
            for gf in list {
                if gf.indices.len() == agenda_length {
                    self.add_drt_reading(gf.meaning.simplify()?, &mut readings)?;
                }
            }
        }
        Ok(readings)
    }

    /// Derive DRT readings directly from a [`DependencyGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn depgraph_to_meaning(&self, depgraph: &DependencyGraph) -> Result<Vec<DrtExpression>> {
        let gfl = self.depgraph_to_glue(depgraph)?;
        let compiled = self.gfl_to_compiled(&gfl)?;
        self.get_readings(compiled)
    }

    /// Derive DRT readings for `sentence` using a caller-supplied dependency parser closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse_to_meaning_with<F>(
        &self,
        sentence: &[&str],
        dep_parse: F,
    ) -> Result<Vec<DrtExpression>>
    where
        F: Fn(&[&str]) -> Result<Vec<DependencyGraph>>,
    {
        let depgraphs = dep_parse(sentence)?;
        let mut all = Vec::new();
        for dg in &depgraphs {
            all.extend(self.depgraph_to_meaning(dg)?);
        }
        Ok(all)
    }

    fn add_drt_reading(
        &self,
        candidate: DrtExpression,
        readings: &mut Vec<DrtExpression>,
    ) -> Result<()> {
        if self.remove_duplicates {
            let fallback;
            let prover: &dyn Prover = match &self.prover {
                Some(p) => p.as_ref(),
                None => {
                    fallback = TableauProver::with_limits(self.limits)?;
                    &fallback
                }
            };
            if let Ok(cand_fol) = candidate.fol() {
                for existing in readings.iter() {
                    if let Ok(ex_fol) = existing.fol() {
                        let iff = Expression::Iff {
                            first: Box::new(ex_fol),
                            second: Box::new(cand_fol.clone()),
                        };
                        if let Ok(true) = prover.prove(Some(&iff), &[]) {
                            return Ok(());
                        }
                    }
                }
            }
        }
        readings.push(candidate);
        Ok(())
    }
}
