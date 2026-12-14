//! Unification, subsumption, deterministic variable bindings, variable renaming,
//! and embedded [`crate::logic::Expression`] beta reduction for [`FeatStruct`].

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::{NltkError, Result};

use crate::logic::{Expression, Variable};

use super::{
    DEFAULT_MAX_FSTRUCT_DEPTH, DEFAULT_MAX_FSTRUCT_NODES, DEFAULT_MAX_UNIFY_STEPS, FeatKey,
    FeatNode, FeatStruct, FeatValue, NodeId,
};

fn fs_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("featstruct", msg)
}

// DD:DQ-16 — Provide Default and builder methods on UnifyConfig.
// DD:DQ-44 — Configure unification bounds, variable renaming, and cycle admission policy.
/// Configuration controlling resource limits, variable renaming, and cycle handling
/// in [`unify_with_config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnifyConfig {
    max_depth: usize,
    max_nodes: usize,
    max_steps: usize,
    rename_vars: bool,
    allow_cycles: bool,
}

impl Default for UnifyConfig {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_FSTRUCT_DEPTH,
            max_nodes: DEFAULT_MAX_FSTRUCT_NODES,
            max_steps: DEFAULT_MAX_UNIFY_STEPS,
            rename_vars: true,
            allow_cycles: true,
        }
    }
}

impl UnifyConfig {
    /// Set the maximum recursion depth permitted during unification.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set the maximum arena node count permitted in the working and result structures.
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Set the maximum number of unification steps before aborting with a domain error.
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Control whether colliding variable names in the second operand are renamed prior to unification.
    pub fn with_rename_vars(mut self, rename_vars: bool) -> Self {
        self.rename_vars = rename_vars;
        self
    }

    /// Control whether cyclic feature structures are permitted (`true`) or rejected (`false`).
    pub fn with_allow_cycles(mut self, allow_cycles: bool) -> Self {
        self.allow_cycles = allow_cycles;
        self
    }

    /// Return the maximum unification recursion depth.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Return the maximum arena node count.
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Return the maximum unification step budget.
    pub fn max_steps(&self) -> usize {
        self.max_steps
    }

    /// Return `true` if colliding variables in the right-hand operand are renamed.
    pub fn rename_vars(&self) -> bool {
        self.rename_vars
    }

    /// Return `true` if cyclic unification results are permitted.
    pub fn allow_cycles(&self) -> bool {
        self.allow_cycles
    }
}

// DD:DQ-44 — Deterministic variable-to-value binding map owning referenced subgraph arena nodes.
/// Deterministic mapping from [`Variable`] to [`FeatValue`] produced and consumed by unification.
///
/// When a variable is bound to a nested feature structure, the referenced subgraph is stored
/// inside `Bindings`'s own safe arena so [`FeatValue::Ref`] nodes remain valid across calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Bindings {
    values: BTreeMap<Variable, FeatValue>,
    arena: BTreeMap<NodeId, FeatNode>,
    next_id: usize,
}

impl Bindings {
    /// Create an empty [`Bindings`] map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the number of bound variables.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Return `true` if no variables are bound.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Return `true` if `var` has a binding.
    pub fn contains_key(&self, var: &Variable) -> bool {
        self.values.contains_key(var)
    }

    /// Borrow the [`FeatValue`] bound to `var`, if present.
    pub fn get(&self, var: &Variable) -> Option<&FeatValue> {
        self.values.get(var)
    }

    /// Extract a standalone [`FeatStruct`] if `var` is bound to a nested feature structure.
    pub fn get_struct(&self, var: &Variable) -> Option<FeatStruct> {
        let FeatValue::Ref(root) = self.values.get(var)? else {
            return None;
        };
        Some(project_subgraph(*root, &self.arena))
    }

    /// Borrow the underlying deterministic `BTreeMap<Variable, FeatValue>`.
    pub fn as_map(&self) -> &BTreeMap<Variable, FeatValue> {
        &self.values
    }

    /// Iterate over `(variable, value)` pairs in deterministic [`Variable`] order.
    pub fn iter(&self) -> impl Iterator<Item = (&Variable, &FeatValue)> {
        self.values.iter()
    }

    /// Insert an atomic (non-`Ref`) [`FeatValue`] binding for `var`.
    ///
    /// To bind a nested [`FeatStruct`], use [`Bindings::insert_struct`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn insert(&mut self, var: Variable, value: FeatValue) -> Result<Option<FeatValue>> {
        if let FeatValue::Ref(id) = value
            && !self.arena.contains_key(&id)
        {
            return Err(fs_err(
                "cannot insert foreign NodeId into Bindings; use Bindings::insert_struct instead",
            ));
        }
        Ok(self.values.insert(var, value))
    }

    /// Bind `var` to a copy of the nested [`FeatStruct`] `fs`.
    pub fn insert_struct(&mut self, var: Variable, fs: &FeatStruct) -> Option<FeatValue> {
        let mut mapping = BTreeMap::new();
        let root = import_subgraph(
            fs.root(),
            fs.nodes(),
            &mut self.arena,
            &mut self.next_id,
            &mut mapping,
        );
        self.values.insert(var, FeatValue::Ref(root))
    }

    /// Clear all bindings and arena nodes.
    pub fn clear(&mut self) {
        self.values.clear();
        self.arena.clear();
        self.next_id = 0;
    }
}

fn import_subgraph(
    root: NodeId,
    src_nodes: &BTreeMap<NodeId, FeatNode>,
    dst_nodes: &mut BTreeMap<NodeId, FeatNode>,
    next_id: &mut usize,
    mapping: &mut BTreeMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&mapped) = mapping.get(&root) {
        return mapped;
    }
    let new_id = NodeId::new(*next_id);
    *next_id += 1;
    mapping.insert(root, new_id);
    // Insert placeholder before recursing so cycles terminate cleanly.
    dst_nodes.insert(new_id, FeatNode::Dict(BTreeMap::new()));

    let cloned = match src_nodes.get(&root) {
        Some(FeatNode::Dict(map)) => {
            let mut new_map = BTreeMap::new();
            for (k, v) in map {
                let new_v = match v {
                    FeatValue::Ref(child) => FeatValue::Ref(import_subgraph(
                        *child, src_nodes, dst_nodes, next_id, mapping,
                    )),
                    other => other.clone(),
                };
                new_map.insert(k.clone(), new_v);
            }
            FeatNode::Dict(new_map)
        }
        Some(FeatNode::List(items)) => {
            let mut new_items = Vec::with_capacity(items.len());
            for v in items {
                let new_v = match v {
                    FeatValue::Ref(child) => FeatValue::Ref(import_subgraph(
                        *child, src_nodes, dst_nodes, next_id, mapping,
                    )),
                    other => other.clone(),
                };
                new_items.push(new_v);
            }
            FeatNode::List(new_items)
        }
        None => FeatNode::Dict(BTreeMap::new()),
    };

    dst_nodes.insert(new_id, cloned);
    new_id
}

fn project_subgraph(root: NodeId, src_nodes: &BTreeMap<NodeId, FeatNode>) -> FeatStruct {
    let mut dst_nodes = BTreeMap::new();
    let mut next_id = 0usize;
    let mut mapping = BTreeMap::new();
    let new_root = import_subgraph(root, src_nodes, &mut dst_nodes, &mut next_id, &mut mapping);
    FeatStruct::from_parts(new_root, dst_nodes)
}

/// Collect all [`Variable`]s occurring inside `fs` (including variables inside embedded
/// [`Expression`] values) in deterministic [`BTreeSet`] order.
pub fn find_variables(fs: &FeatStruct) -> BTreeSet<Variable> {
    let mut vars = BTreeSet::new();
    let mut visited = BTreeSet::new();
    collect_vars(fs, fs.root(), &mut vars, &mut visited);
    vars
}

fn collect_vars(
    fs: &FeatStruct,
    node_id: NodeId,
    vars: &mut BTreeSet<Variable>,
    visited: &mut BTreeSet<NodeId>,
) {
    if !visited.insert(node_id) {
        return;
    }
    let Some(node) = fs.node(node_id) else {
        return;
    };
    let values: Vec<&FeatValue> = match node {
        FeatNode::Dict(map) => map.values().collect(),
        FeatNode::List(items) => items.iter().collect(),
    };
    for val in values {
        match val {
            FeatValue::Variable(v) => {
                vars.insert(v.clone());
            }
            FeatValue::Expression(expr) => {
                vars.extend(expr.variables());
            }
            FeatValue::Ref(child) => collect_vars(fs, *child, vars, visited),
            FeatValue::None | FeatValue::Bool(_) | FeatValue::Int(_) | FeatValue::String(_) => {}
        }
    }
}

/// Deterministically rename variables in `fs` so none collide with `used_vars`.
///
/// If `vars_to_rename` is `Some`, only variables in that set are renamed; otherwise all
/// variables appearing in `fs` are renamed. Naming follows NLTK's convention of stripping
/// trailing ASCII digits and appending the smallest integer `>= 2` absent from `used_vars`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn rename_variables(
    fs: &FeatStruct,
    vars_to_rename: Option<&BTreeSet<Variable>>,
    used_vars: &BTreeSet<Variable>,
) -> Result<FeatStruct> {
    let present = find_variables(fs);
    let mut all_used = used_vars.clone();
    all_used.extend(present.iter().cloned());

    let mut rename_map = BTreeMap::new();
    for var in &present {
        let should_rename = match vars_to_rename {
            Some(subset) => subset.contains(var),
            None => true,
        };
        if !should_rename {
            continue;
        }
        let base = var.name().trim_end_matches(|c: char| c.is_ascii_digit());
        let prefix = if base.is_empty() { var.name() } else { base };
        let mut idx = 2usize;
        let fresh = loop {
            let cand = Variable::new(format!("{prefix}{idx}"))?;
            if !all_used.contains(&cand) {
                all_used.insert(cand.clone());
                break cand;
            }
            idx += 1;
        };
        rename_map.insert(var.clone(), fresh);
    }

    if rename_map.is_empty() {
        return Ok(fs.clone());
    }

    let mut new_nodes = BTreeMap::new();
    for (&id, node) in fs.nodes() {
        let renamed_node = match node {
            FeatNode::Dict(map) => {
                let mut new_map = BTreeMap::new();
                for (k, v) in map {
                    new_map.insert(k.clone(), rename_value(v, &rename_map)?);
                }
                FeatNode::Dict(new_map)
            }
            FeatNode::List(items) => {
                let mut new_items = Vec::with_capacity(items.len());
                for v in items {
                    new_items.push(rename_value(v, &rename_map)?);
                }
                FeatNode::List(new_items)
            }
        };
        new_nodes.insert(id, renamed_node);
    }

    Ok(FeatStruct::from_parts(fs.root(), new_nodes))
}

fn rename_value(val: &FeatValue, rename_map: &BTreeMap<Variable, Variable>) -> Result<FeatValue> {
    match val {
        FeatValue::Variable(v) => match rename_map.get(v) {
            Some(new_v) => Ok(FeatValue::Variable(new_v.clone())),
            None => Ok(FeatValue::Variable(v.clone())),
        },
        FeatValue::Expression(expr) => {
            let mut updated = expr.clone();
            for var in expr.variables() {
                if let Some(new_v) = rename_map.get(&var) {
                    let repl = Expression::from_variable(new_v.clone());
                    updated = updated.replace(&var, &repl, false, true)?;
                }
            }
            Ok(FeatValue::Expression(updated))
        }
        other => Ok(other.clone()),
    }
}

/// Remove all features whose value is a [`FeatValue::Variable`] from `fs`.
pub fn remove_variables(fs: &FeatStruct) -> FeatStruct {
    let mut new_nodes = BTreeMap::new();
    for (&id, node) in fs.nodes() {
        let cleaned = match node {
            FeatNode::Dict(map) => {
                let mut new_map = BTreeMap::new();
                for (k, v) in map {
                    if !matches!(v, FeatValue::Variable(_)) {
                        new_map.insert(k.clone(), v.clone());
                    }
                }
                FeatNode::Dict(new_map)
            }
            FeatNode::List(items) => {
                let new_items = items
                    .iter()
                    .filter(|v| !matches!(v, FeatValue::Variable(_)))
                    .cloned()
                    .collect();
                FeatNode::List(new_items)
            }
        };
        new_nodes.insert(id, cleaned);
    }
    project_subgraph(fs.root(), &new_nodes)
}

// DD:DQ-44 — Substitute variable bindings into feature structures and embedded logic expressions.
/// Return a new [`FeatStruct`] with all variables bound in `bindings` replaced by their values.
///
/// Embedded [`crate::logic::Expression`] values have their variables substituted using capture-avoiding
/// replacement followed by bounded beta reduction (`Expression::simplify`).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn substitute_bindings(fs: &FeatStruct, bindings: &Bindings) -> Result<FeatStruct> {
    if bindings.is_empty() {
        return Ok(fs.clone());
    }

    let mut arena = BTreeMap::new();
    let mut next_id = 0usize;
    let mut fs_map = BTreeMap::new();
    let root = import_subgraph(fs.root(), fs.nodes(), &mut arena, &mut next_id, &mut fs_map);

    let mut bind_node_map = BTreeMap::new();
    let mut work_bindings = BTreeMap::new();
    for (var, val) in &bindings.values {
        let imported = match val {
            FeatValue::Ref(id) => FeatValue::Ref(import_subgraph(
                *id,
                &bindings.arena,
                &mut arena,
                &mut next_id,
                &mut bind_node_map,
            )),
            other => other.clone(),
        };
        work_bindings.insert(var.clone(), imported);
    }

    let forward = BTreeMap::new();
    let mut visited = BTreeSet::new();
    apply_bindings_to_node(
        root,
        &mut arena,
        &forward,
        &work_bindings,
        &mut visited,
        DEFAULT_MAX_FSTRUCT_DEPTH,
    )?;

    Ok(project_subgraph(root, &arena))
}

struct WorkArena<'a> {
    nodes: BTreeMap<NodeId, FeatNode>,
    next_id: usize,
    forward: BTreeMap<NodeId, NodeId>,
    bindings: BTreeMap<Variable, FeatValue>,
    steps: usize,
    config: &'a UnifyConfig,
}

impl<'a> WorkArena<'a> {
    fn new(config: &'a UnifyConfig) -> Self {
        Self {
            nodes: BTreeMap::new(),
            next_id: 0,
            forward: BTreeMap::new(),
            bindings: BTreeMap::new(),
            steps: 0,
            config,
        }
    }

    fn tick(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > self.config.max_steps() {
            return Err(fs_err(format!(
                "unification exceeded maximum step count ({})",
                self.config.max_steps()
            )));
        }
        Ok(())
    }

    fn check_node_budget(&self) -> Result<()> {
        if self.nodes.len() > self.config.max_nodes() {
            return Err(fs_err(format!(
                "unification exceeded maximum node count ({})",
                self.config.max_nodes()
            )));
        }
        Ok(())
    }

    fn find(&mut self, id: NodeId) -> Result<NodeId> {
        let mut cur = id;
        let mut hops = 0usize;
        while let Some(&next) = self.forward.get(&cur) {
            if next == cur {
                break;
            }
            hops += 1;
            if hops > self.config.max_steps() {
                return Err(fs_err(
                    "internal forwarding cycle detected during unification",
                ));
            }
            cur = next;
        }
        // Path compression.
        let mut compress = id;
        while let Some(&next) = self.forward.get(&compress) {
            if next == cur {
                break;
            }
            self.forward.insert(compress, cur);
            compress = next;
        }
        Ok(cur)
    }

    fn deref_value(&mut self, val: FeatValue) -> Result<FeatValue> {
        let mut cur = val;
        let mut seen_vars = BTreeSet::new();
        while let FeatValue::Variable(ref v) = cur {
            if !seen_vars.insert(v.clone()) {
                return Err(fs_err(format!(
                    "cyclic variable binding chain detected for `{v}`"
                )));
            }
            if let Some(bound) = self.bindings.get(v).cloned() {
                cur = bound;
            } else {
                break;
            }
        }
        if let FeatValue::Ref(id) = cur {
            let root = self.find(id)?;
            Ok(FeatValue::Ref(root))
        } else {
            Ok(cur)
        }
    }

    fn unify_nodes(&mut self, id1: NodeId, id2: NodeId, depth: usize) -> Result<Option<NodeId>> {
        self.tick()?;
        if depth > self.config.max_depth() {
            return Err(fs_err(format!(
                "unification exceeded maximum depth ({})",
                self.config.max_depth()
            )));
        }

        let r1 = self.find(id1)?;
        let r2 = self.find(id2)?;
        if r1 == r2 {
            return Ok(Some(r1));
        }

        let n1 = self
            .nodes
            .get(&r1)
            .cloned()
            .ok_or_else(|| fs_err(format!("dangling arena node {}", r1.index())))?;
        let n2 = self
            .nodes
            .get(&r2)
            .cloned()
            .ok_or_else(|| fs_err(format!("dangling arena node {}", r2.index())))?;

        match (n1, n2) {
            (FeatNode::Dict(d1), FeatNode::Dict(d2)) => {
                // Forward r2 -> r1 before recursing so cyclic unifications converge cleanly.
                self.forward.insert(r2, r1);
                let mut all_keys = BTreeSet::new();
                all_keys.extend(d1.keys().cloned());
                all_keys.extend(d2.keys().cloned());

                let mut merged = BTreeMap::new();
                for key in all_keys {
                    let v1 = d1.get(&key).cloned();
                    let v2 = d2.get(&key).cloned();

                    // Special `*slash*` default rule: missing slash defaults to `Bool(false)`.
                    let (v1, v2) = if key == FeatKey::Slash {
                        match (v1, v2) {
                            (Some(a), None) => (Some(a), Some(FeatValue::Bool(false))),
                            (None, Some(b)) => (Some(FeatValue::Bool(false)), Some(b)),
                            pair => pair,
                        }
                    } else {
                        (v1, v2)
                    };

                    let unified = match (v1, v2) {
                        (Some(a), Some(b)) => match self.unify_values(a, b, depth + 1)? {
                            Some(val) => val,
                            None => return Ok(None),
                        },
                        (Some(a), None) => a,
                        (None, Some(b)) => b,
                        (None, None) => continue,
                    };
                    merged.insert(key, unified);
                }

                // r1 may itself have been forwarded while unifying cyclic children!
                let final_root = self.find(r1)?;
                if final_root == r1 {
                    self.nodes.insert(r1, FeatNode::Dict(merged));
                    Ok(Some(r1))
                } else {
                    // Merge into final_root if cyclic children redirected r1.
                    let temp_id = NodeId::new(self.next_id);
                    self.next_id += 1;
                    self.nodes.insert(temp_id, FeatNode::Dict(merged));
                    self.check_node_budget()?;
                    self.unify_nodes(final_root, temp_id, depth + 1)
                }
            }
            (FeatNode::List(l1), FeatNode::List(l2)) => {
                if l1.len() != l2.len() {
                    return Ok(None);
                }
                self.forward.insert(r2, r1);
                let mut merged = Vec::with_capacity(l1.len());
                for (a, b) in l1.into_iter().zip(l2) {
                    match self.unify_values(a, b, depth + 1)? {
                        Some(val) => merged.push(val),
                        None => return Ok(None),
                    }
                }
                let final_root = self.find(r1)?;
                if final_root == r1 {
                    self.nodes.insert(r1, FeatNode::List(merged));
                    Ok(Some(r1))
                } else {
                    let temp_id = NodeId::new(self.next_id);
                    self.next_id += 1;
                    self.nodes.insert(temp_id, FeatNode::List(merged));
                    self.check_node_budget()?;
                    self.unify_nodes(final_root, temp_id, depth + 1)
                }
            }
            _ => Ok(None),
        }
    }

    fn unify_values(
        &mut self,
        v1: FeatValue,
        v2: FeatValue,
        depth: usize,
    ) -> Result<Option<FeatValue>> {
        self.tick()?;
        let val1 = self.deref_value(v1)?;
        let val2 = self.deref_value(v2)?;

        match (val1, val2) {
            (FeatValue::Ref(n1), FeatValue::Ref(n2)) => match self.unify_nodes(n1, n2, depth)? {
                Some(merged) => Ok(Some(FeatValue::Ref(merged))),
                None => Ok(None),
            },
            (FeatValue::Variable(x), FeatValue::Variable(y)) => {
                if x != y {
                    self.bindings.insert(y, FeatValue::Variable(x.clone()));
                }
                Ok(Some(FeatValue::Variable(x)))
            }
            (FeatValue::Variable(x), other) => {
                self.bindings.insert(x, other.clone());
                Ok(Some(other))
            }
            (other, FeatValue::Variable(y)) => {
                self.bindings.insert(y, other.clone());
                Ok(Some(other))
            }
            (FeatValue::None, FeatValue::None) => Ok(Some(FeatValue::None)),
            (FeatValue::Bool(a), FeatValue::Bool(b)) if a == b => Ok(Some(FeatValue::Bool(a))),
            (FeatValue::Int(a), FeatValue::Int(b)) if a == b => Ok(Some(FeatValue::Int(a))),
            (FeatValue::String(a), FeatValue::String(b)) if a == b => {
                Ok(Some(FeatValue::String(a)))
            }
            (FeatValue::Expression(e1), FeatValue::Expression(e2)) if e1 == e2 => {
                Ok(Some(FeatValue::Expression(e1)))
            }
            _ => Ok(None),
        }
    }
}

fn find_readonly(id: NodeId, forward: &BTreeMap<NodeId, NodeId>) -> NodeId {
    let mut cur = id;
    let mut seen = BTreeSet::new();
    while let Some(&next) = forward.get(&cur) {
        if next == cur || !seen.insert(cur) {
            break;
        }
        cur = next;
    }
    cur
}

fn resolve_binding_readonly(
    val: &FeatValue,
    forward: &BTreeMap<NodeId, NodeId>,
    bindings: &BTreeMap<Variable, FeatValue>,
) -> Result<FeatValue> {
    let mut cur = val.clone();
    let mut seen = BTreeSet::new();
    while let FeatValue::Variable(ref v) = cur {
        if !seen.insert(v.clone()) {
            return Err(fs_err(format!(
                "cyclic variable binding chain detected for `{v}`"
            )));
        }
        if let Some(bound) = bindings.get(v) {
            cur = bound.clone();
        } else {
            break;
        }
    }
    if let FeatValue::Ref(id) = cur {
        Ok(FeatValue::Ref(find_readonly(id, forward)))
    } else {
        Ok(cur)
    }
}

fn substitute_expression(
    expr: &Expression,
    forward: &BTreeMap<NodeId, NodeId>,
    bindings: &BTreeMap<Variable, FeatValue>,
    depth: usize,
    max_depth: usize,
) -> Result<Expression> {
    if depth > max_depth {
        return Err(fs_err(format!(
            "expression binding substitution exceeded maximum depth ({max_depth})"
        )));
    }
    let mut current = expr.clone();
    for var in expr.variables() {
        if !bindings.contains_key(&var) {
            continue;
        }
        let resolved =
            resolve_binding_readonly(&FeatValue::Variable(var.clone()), forward, bindings)?;
        let replacement = match resolved {
            FeatValue::Variable(v2) => Expression::from_variable(v2),
            FeatValue::Expression(e2) => {
                substitute_expression(&e2, forward, bindings, depth + 1, max_depth)?
            }
            other => {
                return Err(fs_err(format!(
                    "cannot substitute non-expression value `{other:?}` into logical expression `{expr}` for variable `{var}`"
                )));
            }
        };
        current = current.replace(&var, &replacement, false, true)?;
    }
    current.simplify()
}

fn apply_bindings_to_node(
    node_id: NodeId,
    arena: &mut BTreeMap<NodeId, FeatNode>,
    forward: &BTreeMap<NodeId, NodeId>,
    bindings: &BTreeMap<Variable, FeatValue>,
    visited: &mut BTreeSet<NodeId>,
    max_depth: usize,
) -> Result<()> {
    let canonical = find_readonly(node_id, forward);
    if !visited.insert(canonical) {
        return Ok(());
    }
    let Some(node) = arena.get(&canonical).cloned() else {
        return Ok(());
    };

    let mut children = Vec::new();
    let updated = match node {
        FeatNode::Dict(map) => {
            let mut new_map = BTreeMap::new();
            for (k, v) in map {
                let resolved = resolve_binding_readonly(&v, forward, bindings)?;
                let final_val = match resolved {
                    FeatValue::Ref(child) => {
                        children.push(child);
                        FeatValue::Ref(child)
                    }
                    FeatValue::Expression(expr) => FeatValue::Expression(substitute_expression(
                        &expr, forward, bindings, 0, max_depth,
                    )?),
                    other => other,
                };
                new_map.insert(k, final_val);
            }
            FeatNode::Dict(new_map)
        }
        FeatNode::List(items) => {
            let mut new_items = Vec::with_capacity(items.len());
            for v in items {
                let resolved = resolve_binding_readonly(&v, forward, bindings)?;
                let final_val = match resolved {
                    FeatValue::Ref(child) => {
                        children.push(child);
                        FeatValue::Ref(child)
                    }
                    FeatValue::Expression(expr) => FeatValue::Expression(substitute_expression(
                        &expr, forward, bindings, 0, max_depth,
                    )?),
                    other => other,
                };
                new_items.push(final_val);
            }
            FeatNode::List(new_items)
        }
    };

    arena.insert(canonical, updated);
    for child in children {
        apply_bindings_to_node(child, arena, forward, bindings, visited, max_depth)?;
    }
    Ok(())
}

// DD:DQ-44 — Unify two feature structures returning Ok(None) on failure and Err on limit/cycle violation.
/// Unify two feature structures using [`UnifyConfig::default`].
///
/// Returns `Ok(Some(unified))` on success, `Ok(None)` when the two structures conflict,
/// and `Err(NltkError::Domain { module: "featstruct", .. })` if a resource limit is exceeded
/// or a forbidden cycle is detected.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn unify(
    fs1: &FeatStruct,
    fs2: &FeatStruct,
    bindings: Option<&mut Bindings>,
) -> Result<Option<FeatStruct>> {
    unify_with_config(fs1, fs2, bindings, &UnifyConfig::default())
}

/// Unify two feature structures under an explicit [`UnifyConfig`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn unify_with_config(
    fs1: &FeatStruct,
    fs2: &FeatStruct,
    bindings: Option<&mut Bindings>,
    config: &UnifyConfig,
) -> Result<Option<FeatStruct>> {
    let fs2_owned;
    let fs2_ref = if config.rename_vars() {
        let vars1 = find_variables(fs1);
        let vars2 = find_variables(fs2);
        let collisions: BTreeSet<Variable> = vars1.intersection(&vars2).cloned().collect();
        if collisions.is_empty() {
            fs2
        } else {
            let mut used = vars1;
            used.extend(vars2);
            if let Some(ref b) = bindings {
                used.extend(b.values.keys().cloned());
            }
            fs2_owned = rename_variables(fs2, Some(&collisions), &used)?;
            &fs2_owned
        }
    } else {
        fs2
    };

    let mut work = WorkArena::new(config);
    let mut map1 = BTreeMap::new();
    let root1 = import_subgraph(
        fs1.root(),
        fs1.nodes(),
        &mut work.nodes,
        &mut work.next_id,
        &mut map1,
    );
    work.check_node_budget()?;

    let mut map2 = BTreeMap::new();
    let root2 = import_subgraph(
        fs2_ref.root(),
        fs2_ref.nodes(),
        &mut work.nodes,
        &mut work.next_id,
        &mut map2,
    );
    work.check_node_budget()?;

    if let Some(ref b) = bindings {
        let mut bind_map = BTreeMap::new();
        for (var, val) in &b.values {
            let imported = match val {
                FeatValue::Ref(id) => FeatValue::Ref(import_subgraph(
                    *id,
                    &b.arena,
                    &mut work.nodes,
                    &mut work.next_id,
                    &mut bind_map,
                )),
                other => other.clone(),
            };
            work.bindings.insert(var.clone(), imported);
        }
        work.check_node_budget()?;
    }

    let Some(merged_root) = work.unify_nodes(root1, root2, 0)? else {
        return Ok(None);
    };

    let final_root = work.find(merged_root)?;

    // Apply all accumulated bindings (including Expression beta reduction) across reachable nodes.
    let mut visited = BTreeSet::new();
    apply_bindings_to_node(
        final_root,
        &mut work.nodes,
        &work.forward,
        &work.bindings,
        &mut visited,
        config.max_depth(),
    )?;

    // Also substitute bindings inside any bound subgraph nodes so exported Bindings stay resolved.
    let bound_refs: Vec<NodeId> = work
        .bindings
        .values()
        .filter_map(|v| match v {
            FeatValue::Ref(id) => Some(*id),
            _ => None,
        })
        .collect();
    for br in bound_refs {
        apply_bindings_to_node(
            br,
            &mut work.nodes,
            &work.forward,
            &work.bindings,
            &mut visited,
            config.max_depth(),
        )?;
    }

    let result = project_subgraph(final_root, &work.nodes);
    if result.node_count() > config.max_nodes() {
        return Err(fs_err(format!(
            "unification result exceeds maximum node count ({})",
            config.max_nodes()
        )));
    }
    if !config.allow_cycles() && result.is_cyclic() {
        return Err(fs_err(
            "cyclic feature structure produced by unification when allow_cycles is disabled",
        ));
    }

    if let Some(out_bindings) = bindings {
        let mut new_bindings = Bindings::new();
        let mut export_map = BTreeMap::new();
        for (var, val) in &work.bindings {
            let resolved = resolve_binding_readonly(val, &work.forward, &work.bindings)?;
            let exported = match resolved {
                FeatValue::Ref(id) => FeatValue::Ref(import_subgraph(
                    id,
                    &work.nodes,
                    &mut new_bindings.arena,
                    &mut new_bindings.next_id,
                    &mut export_map,
                )),
                FeatValue::Expression(expr) => FeatValue::Expression(substitute_expression(
                    &expr,
                    &work.forward,
                    &work.bindings,
                    0,
                    config.max_depth(),
                )?),
                other => other,
            };
            new_bindings.values.insert(var.clone(), exported);
        }
        *out_bindings = new_bindings;
    }

    Ok(Some(result))
}

// DD:DQ-44 — Subsumption defined as fs2 == unify(fs1, fs2) including reentrance parity.
/// Return `true` if `fs1` subsumes `fs2` (that is, `fs2` is at least as specific as `fs1`,
/// including reentrance structure).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn subsumes(fs1: &FeatStruct, fs2: &FeatStruct) -> Result<bool> {
    match unify(fs1, fs2, None)? {
        Some(unified) => Ok(fs2.equal_values(&unified, true)),
        None => Ok(false),
    }
}
