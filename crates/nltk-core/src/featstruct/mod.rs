//! Safe Rust arena-graph feature structures ([`FeatStruct`], [`FeatDict`], [`FeatList`]),
//! reentrance and cycle detection, unification, subsumption, and string codecs.
//!
//! Mirrors Python `nltk.featstruct` using an index-addressed arena graph instead of cyclic
//! heap pointers, enforcing deterministic variable bindings ([`Bindings`]) and explicit depth,
//! node, and step bounds ([`DEFAULT_MAX_FSTRUCT_DEPTH`], [`DEFAULT_MAX_FSTRUCT_NODES`],
//! [`DEFAULT_MAX_UNIFY_STEPS`]).
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::featstruct::{FeatStruct, unify};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let a = FeatStruct::from_string("[AGR=[NUM=sg, PER=3]]")?;
//! let b = FeatStruct::from_string("[AGR=[NUM=?n], CAT=NP]")?;
//! let unified = unify(&a, &b, None)?.expect("compatible feature structures");
//! assert!(unified.to_string().contains("CAT='NP'") || unified.to_string().contains("CAT=NP"));
//! # Ok(())
//! # }
//! ```

mod format;
mod parser;
mod unify;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};

use nltk_resf_infra::{NltkError, Result};

use crate::logic::{Expression, Variable};

pub use parser::FeatStructParseConfig;
pub use unify::{
    Bindings, UnifyConfig, find_variables, remove_variables, rename_variables, substitute_bindings,
    subsumes, unify, unify_with_config,
};

// DD:DQ-44 — Bound feature structure parser depth, arena node count, and unification step count.
/// Default maximum bracket nesting depth accepted by [`FeatStruct::from_string`].
pub const DEFAULT_MAX_FSTRUCT_DEPTH: usize = 100;

/// Default maximum arena node count permitted in parsing and unification.
pub const DEFAULT_MAX_FSTRUCT_NODES: usize = 10_000;

/// Default maximum step budget permitted during unification.
pub const DEFAULT_MAX_UNIFY_STEPS: usize = 100_000;

fn fs_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("featstruct", msg)
}

// DD:DQ-43 — Index arena nodes safely without Rc/RefCell or unsafe pointers.
/// Index identifying a node inside a [`FeatStruct`] arena graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// Create a [`NodeId`] from a zero-based arena index.
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    /// Return the zero-based arena index.
    pub const fn index(self) -> usize {
        self.0
    }
}

// DD:DQ-16 — Mark extensible feature key enum #[non_exhaustive].
// DD:DQ-43 — Distinguish special `*type*` and `*slash*` keys from regular feature names.
/// Feature key inside a [`FeatNode::Dict`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FeatKey {
    /// Special prefix type feature (`*type*`).
    Type,
    /// Special slash category feature (`*slash*`, default `Bool(false)`).
    Slash,
    /// Regular named feature key.
    Name(String),
}

impl FeatKey {
    /// Return the special `*type*` feature key.
    pub fn type_key() -> Self {
        Self::Type
    }

    /// Return the special `*slash*` feature key.
    pub fn slash_key() -> Self {
        Self::Slash
    }

    /// Construct a regular named feature key.
    pub fn name(name: impl Into<String>) -> Self {
        Self::Name(name.into())
    }

    /// Borrow the canonical display name of this key (`"*type*"`, `"*slash*"`, or feature name).
    pub fn as_str(&self) -> &str {
        match self {
            Self::Type => "*type*",
            Self::Slash => "*slash*",
            Self::Name(name) => name.as_str(),
        }
    }
}

impl From<&str> for FeatKey {
    fn from(s: &str) -> Self {
        match s {
            "*type*" => Self::Type,
            "*slash*" => Self::Slash,
            other => Self::Name(other.to_string()),
        }
    }
}

impl From<String> for FeatKey {
    fn from(s: String) -> Self {
        match s.as_str() {
            "*type*" => Self::Type,
            "*slash*" => Self::Slash,
            _ => Self::Name(s),
        }
    }
}

impl fmt::Display for FeatKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// DD:DQ-16 — Mark extensible feature value enum #[non_exhaustive].
// DD:DQ-43 — Represent atomic, variable, logic Expression, and reentrant arena reference values.
/// Value stored under a feature key or inside a feature list.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FeatValue {
    /// Explicit null / empty value (`None`).
    None,
    /// Boolean feature value (`+feat` / `-feat`, `True` / `False`).
    Bool(bool),
    /// Signed 64-bit integer feature value.
    Int(i64),
    /// String / symbolic feature value.
    String(String),
    /// Unification variable (`?x`).
    Variable(Variable),
    /// Embedded first-order logic / lambda calculus expression (`<...>`).
    Expression(Expression),
    /// Reference to a nested or reentrant [`FeatNode`] inside the owning arena.
    Ref(NodeId),
}

// DD:DQ-43 — Represent arena nodes as deterministic BTreeMap dicts or ordered lists.
/// Node stored inside a [`FeatStruct`] arena graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FeatNode {
    /// Feature-value mapping keyed deterministically by [`FeatKey`].
    Dict(BTreeMap<FeatKey, FeatValue>),
    /// Ordered sequence of feature values.
    List(Vec<FeatValue>),
}

// DD:DQ-43 — Value-owned, Send + Sync arena-graph feature structure supporting reentrancy and cycles.
/// Thread-safe, value-owned feature structure backed by a deterministic arena graph.
///
/// Equality (`PartialEq`, `Eq`), ordering (`PartialOrd`, `Ord`), and hashing (`Hash`) compare
/// full graph isomorphism including reentrant structure sharing and cycles (matching Python
/// NLTK's `equal_values(other, check_reentrances=True)`).
#[derive(Debug, Clone)]
pub struct FeatStruct {
    root: NodeId,
    nodes: BTreeMap<NodeId, FeatNode>,
}

impl Default for FeatStruct {
    fn default() -> Self {
        Self::new_dict()
    }
}

impl FeatStruct {
    /// Create an empty dictionary feature structure (`[]`).
    pub fn new_dict() -> Self {
        let root = NodeId::new(0);
        let mut nodes = BTreeMap::new();
        nodes.insert(root, FeatNode::Dict(BTreeMap::new()));
        Self { root, nodes }
    }

    /// Create an empty list feature structure.
    pub fn new_list() -> Self {
        let root = NodeId::new(0);
        let mut nodes = BTreeMap::new();
        nodes.insert(root, FeatNode::List(Vec::new()));
        Self { root, nodes }
    }

    pub(crate) fn from_parts(root: NodeId, nodes: BTreeMap<NodeId, FeatNode>) -> Self {
        Self { root, nodes }
    }

    /// Parse a feature structure from string notation using [`FeatStructParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &FeatStructParseConfig::default())
    }

    /// Parse a feature structure from string notation under an explicit [`FeatStructParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_string_with_config(input: &str, config: &FeatStructParseConfig) -> Result<Self> {
        parser::parse_featstruct(input, config)
    }

    /// Return the root [`NodeId`] of this arena graph.
    pub fn root(&self) -> NodeId {
        self.root
    }

    /// Borrow the underlying arena node table.
    pub fn nodes(&self) -> &BTreeMap<NodeId, FeatNode> {
        &self.nodes
    }

    /// Borrow a single [`FeatNode`] by its [`NodeId`].
    pub fn node(&self, id: NodeId) -> Option<&FeatNode> {
        self.nodes.get(&id)
    }

    /// Return the number of arena nodes currently owned by this feature structure.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if the root node is a [`FeatNode::Dict`].
    pub fn is_dict(&self) -> bool {
        matches!(self.nodes.get(&self.root), Some(FeatNode::Dict(_)))
    }

    /// Return `true` if the root node is a [`FeatNode::List`].
    pub fn is_list(&self) -> bool {
        matches!(self.nodes.get(&self.root), Some(FeatNode::List(_)))
    }

    /// Look up a top-level feature on a dictionary root.
    pub fn get(&self, key: &FeatKey) -> Option<&FeatValue> {
        match self.nodes.get(&self.root) {
            Some(FeatNode::Dict(map)) => map.get(key),
            _ => None,
        }
    }

    /// Look up a feature along a path of dictionary keys starting at the root.
    pub fn get_path(&self, path: &[FeatKey]) -> Option<&FeatValue> {
        if path.is_empty() {
            return None;
        }
        let mut current = self.root;
        for (idx, key) in path.iter().enumerate() {
            let FeatNode::Dict(map) = self.nodes.get(&current)? else {
                return None;
            };
            let val = map.get(key)?;
            if idx + 1 == path.len() {
                return Some(val);
            }
            let FeatValue::Ref(next_id) = val else {
                return None;
            };
            current = *next_id;
        }
        None
    }

    /// Return the `*type*` feature value if the root is a dictionary containing `FeatKey::Type`.
    pub fn type_value(&self) -> Option<&FeatValue> {
        self.get(&FeatKey::Type)
    }

    /// Insert a top-level atomic feature into a dictionary root.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn insert_feature(&mut self, key: FeatKey, value: FeatValue) -> Result<()> {
        if let FeatValue::Ref(id) = value
            && !self.nodes.contains_key(&id)
        {
            return Err(fs_err(format!(
                "cannot insert dangling NodeId {}",
                id.index()
            )));
        }
        match self.nodes.get_mut(&self.root) {
            Some(FeatNode::Dict(map)) => {
                map.insert(key, value);
                Ok(())
            }
            _ => Err(fs_err(
                "cannot insert named feature into a non-dictionary feature structure",
            )),
        }
    }

    /// Insert a nested [`FeatStruct`] under `key` on a dictionary root, copying its subgraph
    /// into this arena and returning the new root [`NodeId`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn insert_substruct(&mut self, key: FeatKey, child: &FeatStruct) -> Result<NodeId> {
        if !self.is_dict() {
            return Err(fs_err(
                "cannot insert named substruct into a non-dictionary feature structure",
            ));
        }
        let mut next_id = self
            .nodes
            .keys()
            .next_back()
            .map(|id| id.index() + 1)
            .unwrap_or(0);
        let mut mapping = BTreeMap::new();
        let child_root = copy_into_arena(
            child.root(),
            child.nodes(),
            &mut self.nodes,
            &mut next_id,
            &mut mapping,
        );
        if let Some(FeatNode::Dict(map)) = self.nodes.get_mut(&self.root) {
            map.insert(key, FeatValue::Ref(child_root));
        }
        Ok(child_root)
    }

    /// Return `true` if any reachable path from the root forms a directed cycle.
    pub fn is_cyclic(&self) -> bool {
        let mut color: BTreeMap<NodeId, u8> = BTreeMap::new();
        self.dfs_cyclic(self.root, &mut color)
    }

    fn dfs_cyclic(&self, id: NodeId, color: &mut BTreeMap<NodeId, u8>) -> bool {
        color.insert(id, 1); // GRAY
        if let Some(node) = self.nodes.get(&id) {
            let children: Vec<NodeId> = match node {
                FeatNode::Dict(map) => map
                    .values()
                    .filter_map(|v| match v {
                        FeatValue::Ref(c) => Some(*c),
                        _ => None,
                    })
                    .collect(),
                FeatNode::List(items) => items
                    .iter()
                    .filter_map(|v| match v {
                        FeatValue::Ref(c) => Some(*c),
                        _ => None,
                    })
                    .collect(),
            };
            for child in children {
                match color.get(&child).copied().unwrap_or(0) {
                    1 => return true,
                    0 if self.dfs_cyclic(child, color) => return true,
                    _ => {}
                }
            }
        }
        color.insert(id, 2); // BLACK
        false
    }

    /// Unify `self` with `other` using [`UnifyConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn unify(&self, other: &Self, bindings: Option<&mut Bindings>) -> Result<Option<Self>> {
        unify(self, other, bindings)
    }

    /// Unify `self` with `other` using an explicit [`UnifyConfig`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn unify_with_config(
        &self,
        other: &Self,
        bindings: Option<&mut Bindings>,
        config: &UnifyConfig,
    ) -> Result<Option<Self>> {
        unify_with_config(self, other, bindings, config)
    }

    /// Return `true` if `self` subsumes `other`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn subsumes(&self, other: &Self) -> Result<bool> {
        subsumes(self, other)
    }

    /// Substitute bound variables from `bindings` into `self`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn substitute_bindings(&self, bindings: &Bindings) -> Result<Self> {
        substitute_bindings(self, bindings)
    }

    /// Collect all variables referenced in `self`.
    pub fn variables(&self) -> BTreeSet<Variable> {
        find_variables(self)
    }

    /// Rename variables in `self` to avoid collisions with `used_vars`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn rename_variables(
        &self,
        vars_to_rename: Option<&BTreeSet<Variable>>,
        used_vars: &BTreeSet<Variable>,
    ) -> Result<Self> {
        rename_variables(self, vars_to_rename, used_vars)
    }

    /// Return a copy of `self` with all variable-valued features removed.
    pub fn remove_variables(&self) -> Self {
        remove_variables(self)
    }

    // DD:DQ-44 — Compare feature structures with optional reentrance isomorphism checking.
    /// Check whether `self` and `other` assign equal values to every path.
    ///
    /// When `check_reentrance` is `true`, the two structures must also share the exact same
    /// reentrant pointer topology (equivalent to `self == other`).
    pub fn equal_values(&self, other: &Self, check_reentrance: bool) -> bool {
        let mut visited_self = BTreeMap::new();
        let mut visited_other = BTreeMap::new();
        let mut visited_pairs = BTreeSet::new();
        let mut next_tag = 0usize;
        self.eq_nodes(
            self.root,
            other,
            other.root,
            check_reentrance,
            &mut visited_self,
            &mut visited_other,
            &mut visited_pairs,
            &mut next_tag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eq_nodes(
        &self,
        id1: NodeId,
        other: &Self,
        id2: NodeId,
        check_reentrance: bool,
        visited_self: &mut BTreeMap<NodeId, usize>,
        visited_other: &mut BTreeMap<NodeId, usize>,
        visited_pairs: &mut BTreeSet<(NodeId, NodeId)>,
        next_tag: &mut usize,
    ) -> bool {
        if check_reentrance {
            match (visited_self.get(&id1), visited_other.get(&id2)) {
                (Some(t1), Some(t2)) => return t1 == t2,
                (Some(_), None) | (None, Some(_)) => return false,
                (None, None) => {
                    let tag = *next_tag;
                    *next_tag += 1;
                    visited_self.insert(id1, tag);
                    visited_other.insert(id2, tag);
                }
            }
        } else if !visited_pairs.insert((id1, id2)) {
            return true;
        }

        match (self.nodes.get(&id1), other.nodes.get(&id2)) {
            (Some(FeatNode::Dict(d1)), Some(FeatNode::Dict(d2))) => {
                if d1.len() != d2.len() {
                    return false;
                }
                for ((k1, v1), (k2, v2)) in d1.iter().zip(d2.iter()) {
                    if k1 != k2 {
                        return false;
                    }
                    if !self.eq_values(
                        v1,
                        other,
                        v2,
                        check_reentrance,
                        visited_self,
                        visited_other,
                        visited_pairs,
                        next_tag,
                    ) {
                        return false;
                    }
                }
                true
            }
            (Some(FeatNode::List(l1)), Some(FeatNode::List(l2))) => {
                if l1.len() != l2.len() {
                    return false;
                }
                for (v1, v2) in l1.iter().zip(l2.iter()) {
                    if !self.eq_values(
                        v1,
                        other,
                        v2,
                        check_reentrance,
                        visited_self,
                        visited_other,
                        visited_pairs,
                        next_tag,
                    ) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eq_values(
        &self,
        v1: &FeatValue,
        other: &Self,
        v2: &FeatValue,
        check_reentrance: bool,
        visited_self: &mut BTreeMap<NodeId, usize>,
        visited_other: &mut BTreeMap<NodeId, usize>,
        visited_pairs: &mut BTreeSet<(NodeId, NodeId)>,
        next_tag: &mut usize,
    ) -> bool {
        match (v1, v2) {
            (FeatValue::Ref(c1), FeatValue::Ref(c2)) => self.eq_nodes(
                *c1,
                other,
                *c2,
                check_reentrance,
                visited_self,
                visited_other,
                visited_pairs,
                next_tag,
            ),
            (a, b) => a == b,
        }
    }

    /// Canonicalize reachable nodes in deterministic pre-order DFS for `Eq`, `Ord`, and `Hash`.
    fn canonical_nodes(&self) -> Vec<FeatNode> {
        let mut mapping: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        let mut out: Vec<FeatNode> = Vec::new();
        self.canonicalize_dfs(self.root, &mut mapping, &mut out);
        out
    }

    fn canonicalize_dfs(
        &self,
        id: NodeId,
        mapping: &mut BTreeMap<NodeId, NodeId>,
        out: &mut Vec<FeatNode>,
    ) -> NodeId {
        if let Some(&mapped) = mapping.get(&id) {
            return mapped;
        }
        let new_id = NodeId::new(out.len());
        mapping.insert(id, new_id);
        out.push(FeatNode::Dict(BTreeMap::new()));

        let converted = match self.nodes.get(&id) {
            Some(FeatNode::Dict(map)) => {
                let mut new_map = BTreeMap::new();
                for (k, v) in map {
                    let new_v = match v {
                        FeatValue::Ref(c) => {
                            FeatValue::Ref(self.canonicalize_dfs(*c, mapping, out))
                        }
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
                        FeatValue::Ref(c) => {
                            FeatValue::Ref(self.canonicalize_dfs(*c, mapping, out))
                        }
                        other => other.clone(),
                    };
                    new_items.push(new_v);
                }
                FeatNode::List(new_items)
            }
            None => FeatNode::Dict(BTreeMap::new()),
        };

        out[new_id.index()] = converted;
        new_id
    }

    /// Format this feature structure as a multi-line Feature Value Matrix (FVM).
    pub fn pformat(&self) -> String {
        format::format_fvm(self)
    }
}

fn copy_into_arena(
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
    dst_nodes.insert(new_id, FeatNode::Dict(BTreeMap::new()));

    let cloned = match src_nodes.get(&root) {
        Some(FeatNode::Dict(map)) => {
            let mut new_map = BTreeMap::new();
            for (k, v) in map {
                let new_v = match v {
                    FeatValue::Ref(c) => {
                        FeatValue::Ref(copy_into_arena(*c, src_nodes, dst_nodes, next_id, mapping))
                    }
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
                    FeatValue::Ref(c) => {
                        FeatValue::Ref(copy_into_arena(*c, src_nodes, dst_nodes, next_id, mapping))
                    }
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

impl PartialEq for FeatStruct {
    fn eq(&self, other: &Self) -> bool {
        self.equal_values(other, true)
    }
}

impl Eq for FeatStruct {}

impl PartialOrd for FeatStruct {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FeatStruct {
    fn cmp(&self, other: &Self) -> Ordering {
        self.canonical_nodes().cmp(&other.canonical_nodes())
    }
}

impl Hash for FeatStruct {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canonical_nodes().hash(state);
    }
}

impl fmt::Display for FeatStruct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&format::format_compact(self))
    }
}

// DD:DQ-43 — Thin typed wrapper guaranteeing the root node is a FeatNode::Dict.
/// Dictionary-rooted [`FeatStruct`] view and constructor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FeatDict(FeatStruct);

impl FeatDict {
    /// Create an empty [`FeatDict`] (`[]`).
    pub fn new() -> Self {
        Self(FeatStruct::new_dict())
    }

    /// Parse a dictionary feature structure using [`FeatStructParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &FeatStructParseConfig::default())
    }

    /// Parse a dictionary feature structure under an explicit [`FeatStructParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_string_with_config(input: &str, config: &FeatStructParseConfig) -> Result<Self> {
        let fs = FeatStruct::from_string_with_config(input, config)?;
        Self::try_from(fs)
    }

    /// Borrow the underlying [`FeatStruct`].
    pub fn as_featstruct(&self) -> &FeatStruct {
        &self.0
    }

    /// Consume this wrapper and return the underlying [`FeatStruct`].
    pub fn into_featstruct(self) -> FeatStruct {
        self.0
    }

    /// Look up a top-level feature value by `key`.
    pub fn get(&self, key: &FeatKey) -> Option<&FeatValue> {
        self.0.get(key)
    }

    /// Insert a top-level feature into this dictionary.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn insert(&mut self, key: FeatKey, value: FeatValue) -> Result<()> {
        self.0.insert_feature(key, value)
    }

    /// Return the number of top-level features in this dictionary.
    pub fn len(&self) -> usize {
        match self.0.node(self.0.root()) {
            Some(FeatNode::Dict(map)) => map.len(),
            _ => 0,
        }
    }

    /// Return `true` if this dictionary has no top-level features.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Format as a multi-line Feature Value Matrix.
    pub fn pformat(&self) -> String {
        self.0.pformat()
    }
}

impl TryFrom<FeatStruct> for FeatDict {
    type Error = NltkError;

    fn try_from(fs: FeatStruct) -> Result<Self> {
        if fs.is_dict() {
            Ok(Self(fs))
        } else {
            Err(fs_err("expected dictionary-rooted feature structure"))
        }
    }
}

impl From<FeatDict> for FeatStruct {
    fn from(dict: FeatDict) -> Self {
        dict.0
    }
}

impl fmt::Display for FeatDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

// DD:DQ-43 — Thin typed wrapper guaranteeing the root node is a FeatNode::List.
/// List-rooted [`FeatStruct`] view and constructor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FeatList(FeatStruct);

impl Default for FeatList {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatList {
    /// Create an empty [`FeatList`].
    pub fn new() -> Self {
        Self(FeatStruct::new_list())
    }

    /// Parse a list feature structure using [`FeatStructParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &FeatStructParseConfig::default())
    }

    /// Parse a list feature structure under an explicit [`FeatStructParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_string_with_config(input: &str, config: &FeatStructParseConfig) -> Result<Self> {
        let fs = FeatStruct::from_string_with_config(input, config)?;
        if fs.is_dict() && matches!(fs.node(fs.root()), Some(FeatNode::Dict(m)) if m.is_empty()) {
            return Ok(Self::new());
        }
        Self::try_from(fs)
    }

    /// Borrow the underlying [`FeatStruct`].
    pub fn as_featstruct(&self) -> &FeatStruct {
        &self.0
    }

    /// Consume this wrapper and return the underlying [`FeatStruct`].
    pub fn into_featstruct(self) -> FeatStruct {
        self.0
    }

    /// Borrow the element at `index`, if within bounds.
    pub fn get(&self, index: usize) -> Option<&FeatValue> {
        match self.0.node(self.0.root()) {
            Some(FeatNode::List(items)) => items.get(index),
            _ => None,
        }
    }

    /// Append a value to this feature list.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn push(&mut self, value: FeatValue) -> Result<()> {
        if let FeatValue::Ref(id) = value
            && !self.0.nodes.contains_key(&id)
        {
            return Err(fs_err(format!(
                "cannot push dangling NodeId {}",
                id.index()
            )));
        }
        match self.0.nodes.get_mut(&self.0.root) {
            Some(FeatNode::List(items)) => {
                items.push(value);
                Ok(())
            }
            _ => Err(fs_err("expected list-rooted feature structure")),
        }
    }

    /// Return the number of elements in this list.
    pub fn len(&self) -> usize {
        match self.0.node(self.0.root()) {
            Some(FeatNode::List(items)) => items.len(),
            _ => 0,
        }
    }

    /// Return `true` if this list contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Format this feature list.
    pub fn pformat(&self) -> String {
        self.0.pformat()
    }
}

impl TryFrom<FeatStruct> for FeatList {
    type Error = NltkError;

    fn try_from(fs: FeatStruct) -> Result<Self> {
        if fs.is_list() {
            Ok(Self(fs))
        } else {
            Err(fs_err("expected list-rooted feature structure"))
        }
    }
}

impl From<FeatList> for FeatStruct {
    fn from(list: FeatList) -> Self {
        list.0
    }
}

impl fmt::Display for FeatList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn types_are_send_sync_static() {
        assert_send_sync_static::<NodeId>();
        assert_send_sync_static::<FeatKey>();
        assert_send_sync_static::<FeatValue>();
        assert_send_sync_static::<FeatNode>();
        assert_send_sync_static::<FeatStruct>();
        assert_send_sync_static::<FeatDict>();
        assert_send_sync_static::<FeatList>();
        assert_send_sync_static::<Bindings>();
        assert_send_sync_static::<FeatStructParseConfig>();
        assert_send_sync_static::<UnifyConfig>();
    }

    #[test]
    fn featstruct_doctest_parsing_and_formatting_golden_parity() {
        assert_eq!(FeatStruct::from_string("[]").unwrap().to_string(), "[]");
        assert_eq!(
            FeatStruct::from_string("[a=12, b=-33, c=0]")
                .unwrap()
                .to_string(),
            "[a=12, b=-33, c=0]"
        );
        assert_eq!(
            FeatStruct::from_string("[-bar, +baz, +foo]")
                .unwrap()
                .to_string(),
            "[-bar, +baz, +foo]"
        );
        assert_eq!(
            FeatStruct::from_string("[bar=True, baz=False, foo=None]")
                .unwrap()
                .to_string(),
            "[+bar, -baz, foo=None]"
        );
        assert_eq!(
            FeatStruct::from_string("NP/VP").unwrap().to_string(),
            "NP[]/VP[]"
        );
        assert_eq!(
            FeatStruct::from_string("?x/?x").unwrap().to_string(),
            "?x[]/?x[]"
        );
        assert_eq!(
            FeatStruct::from_string("[*slash*=a, x=b, *type*=\"NP\"]")
                .unwrap()
                .to_string(),
            "NP[x='b']/a[]"
        );
        assert_eq!(
            FeatStruct::from_string("S[sem=<app(?subj, ?vp)>]")
                .unwrap()
                .to_string(),
            "S[sem=<?subj(?vp)>]"
        );

        let fvm = FeatStruct::from_string("[TENSE='past', NUM='sg']")
            .unwrap()
            .pformat();
        assert_eq!(fvm, "[ NUM   = 'sg'   ]\n[ TENSE = 'past' ]");

        let list = FeatList::from_string("[1, 2, 'three']").unwrap();
        assert_eq!(list.len(), 3);
        assert_eq!(list.to_string(), "[1, 2, 'three']");
    }

    #[test]
    fn featstruct_doctest_reentrant_unification_and_slash_default() {
        // Basic reentrant unification:
        let fs4 = FeatStruct::from_string("[A=(1)[B=b], E=[F->(1)]]").unwrap();
        let fs5 = FeatStruct::from_string("[A=[C='c'], E=[F=[D='d']]]").unwrap();
        let u1 = fs4.unify(&fs5, None).unwrap().unwrap();
        let u2 = fs5.unify(&fs4, None).unwrap().unwrap();
        assert_eq!(u1.to_string(), "[A=(1)[B='b', C='c', D='d'], E=[F->(1)]]");
        assert_eq!(u1, u2);

        // Forward pointers on both sides (SVN rev 5167 regression):
        let r1 = FeatStruct::from_string("[a=[x=1], b=?x, c=?x]").unwrap();
        let r2 = FeatStruct::from_string("[a=(1)[], b->(1), c=[x=2]]").unwrap();
        assert_eq!(r1.unify(&r2, None).unwrap(), None);

        // SLASH defaults to Bool(false), so NP[]/VP[] does not unify with NP[]:
        let s1 = FeatStruct::from_string("NP[]/VP").unwrap();
        let s2 = FeatStruct::from_string("NP[]").unwrap();
        assert_eq!(s1.unify(&s2, None).unwrap(), None);

        // Variable renaming by default:
        let v1 = FeatStruct::from_string("[a=?x]").unwrap();
        let v2 = FeatStruct::from_string("[b=?x]").unwrap();
        assert_eq!(
            v1.unify(&v2, None).unwrap().unwrap().to_string(),
            "[a=?x, b=?x2]"
        );

        // Aliased variables:
        let a1 = FeatStruct::from_string("[a=?x, b=?x]").unwrap();
        let a2 = FeatStruct::from_string("[b=?y, c=?y]").unwrap();
        let mut bindings = Bindings::new();
        let a3 = a1.unify(&a2, Some(&mut bindings)).unwrap().unwrap();
        assert_eq!(a3.to_string(), "[a=?x, b=?x, c=?x]");
        assert_eq!(
            bindings.get(&Variable::new("?y").unwrap()),
            Some(&FeatValue::Variable(Variable::new("?x").unwrap()))
        );
    }

    #[test]
    fn featstruct_cyclic_unification_and_allow_cycles_toggle() {
        let fs1 = FeatStruct::from_string("[F=(1)[], G->(1)]").unwrap();
        let fs2 = FeatStruct::from_string("[F=[H=(2)[]], G->(2)]").unwrap();

        let cyclic = fs1.unify(&fs2, None).unwrap().unwrap();
        assert!(cyclic.is_cyclic());
        assert_eq!(cyclic.to_string(), "[F=(1)[H->(1)], G->(1)]");

        // Disallowing cycles must raise Domain error.
        let err = fs1
            .unify_with_config(&fs2, None, &UnifyConfig::default().with_allow_cycles(false))
            .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "featstruct",
                ..
            }
        ));

        // Isomorphism with and without reentrance checking:
        let a = FeatStruct::from_string("(1)[x->(1)]").unwrap();
        let b = FeatStruct::from_string("(1)[x->(1)]").unwrap();
        let c = FeatStruct::from_string("(1)[x=[x->(1)]]").unwrap();
        let d = FeatStruct::from_string("[x=(1)[x->(1)]]").unwrap();
        assert!(a.equal_values(&b, true));
        assert!(!a.equal_values(&c, true));
        assert!(a.equal_values(&c, false));
        assert!(!c.equal_values(&d, true));
        assert!(c.equal_values(&d, false));
    }

    #[test]
    fn featstruct_sem_lambda_unification_and_beta_reduction() {
        let rule = FeatStruct::from_string("S[SEM=<?vp(?np)>]").unwrap();
        let np_sem = FeatStruct::from_string("NP[SEM=<john>]").unwrap();
        let vp_sem = FeatStruct::from_string("VP[SEM=<\\x.walk(x)>]").unwrap();

        let mut bindings = Bindings::new();
        bindings
            .insert(
                Variable::new("?np").unwrap(),
                np_sem.get(&FeatKey::name("SEM")).unwrap().clone(),
            )
            .unwrap();
        bindings
            .insert(
                Variable::new("?vp").unwrap(),
                vp_sem.get(&FeatKey::name("SEM")).unwrap().clone(),
            )
            .unwrap();

        let resolved = rule.substitute_bindings(&bindings).unwrap();
        assert_eq!(resolved.to_string(), "S[SEM=<walk(john)>]");

        // Direct unification matching featstruct.doctest line 988:
        let lhs = FeatStruct::from_string("[x=<\\P y.P(z,y)>, y=?z]").unwrap();
        let rhs = FeatStruct::from_string("[y=<John>]").unwrap();
        // Substitute ?z inside x by using matching variable name `?z`:
        let lhs2 = FeatStruct::from_string("[x=<\\P y.P(?z,y)>, y=?z]").unwrap();
        let unified = lhs2.unify(&rhs, None).unwrap().unwrap();
        assert_eq!(unified.to_string(), "[x=<\\P y.P(John,y)>, y=<John>]");
        assert!(lhs.unify(&rhs, None).unwrap().is_some());
    }

    #[test]
    fn featstruct_subsumes_and_security_limits() {
        let general = FeatStruct::from_string("NP[NUM=?n]").unwrap();
        let specific = FeatStruct::from_string("NP[NUM='sg', PER=3]").unwrap();
        assert!(general.subsumes(&specific).unwrap());
        assert!(!specific.subsumes(&general).unwrap());

        // Deeply nested parse exceeding max_depth must fail cleanly.
        let deep = format!("{}{}", "[a=".repeat(25), "]".repeat(25));
        let err = FeatStruct::from_string_with_config(
            &deep,
            &FeatStructParseConfig::default().with_max_depth(10),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "featstruct",
                ..
            }
        ));

        // Unification step budget guard:
        let f1 = FeatStruct::from_string("[a=[b=[c=[d=1]]]]").unwrap();
        let f2 = FeatStruct::from_string("[a=[b=[c=[d=1]]]]").unwrap();
        let err = f1
            .unify_with_config(&f2, None, &UnifyConfig::default().with_max_steps(2))
            .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "featstruct",
                ..
            }
        ));
    }
}
