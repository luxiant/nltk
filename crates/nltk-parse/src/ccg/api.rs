//! Combinatory Categorial Grammar (CCG) categories, directions, and bounded unification
//! without global mutable variable counters.

use std::fmt;

use nltk_resf_infra::{NltkError, Result};

fn ccg_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("ccg", msg)
}

// DD:DQ-16 — Mark extensible Direction enum #[non_exhaustive].
// DD:DQ-134 — Value-owned CCG application direction carrying modality restrictions.
/// Direction and combinator-modality restrictions (`'.'`, `','`, `'_'`) of a functional CCG category.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Direction {
    /// Forward slash (`/`): functor expects its argument to the right.
    Forward {
        /// Modality restriction string (`""`, `"."`, `","`, `".,"`, `",."`, or `"_"`).
        restrictions: String,
    },
    /// Backward slash (`\`): functor expects its argument to the left.
    Backward {
        /// Modality restriction string (`""`, `"."`, `","`, `".,"`, `",."`, or `"_"`).
        restrictions: String,
    },
}

impl Direction {
    /// Construct a validated [`Direction`] from slash character (`'/'` or `'\\'`) and restriction string.
    ///
    /// Rejects invalid slash characters, unsupported restriction characters, and double variable
    /// modalities (`"__"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn new(slash: char, restrictions: &str) -> Result<Self> {
        validate_restrictions(restrictions)?;
        match slash {
            '/' => Ok(Self::Forward {
                restrictions: restrictions.to_string(),
            }),
            '\\' => Ok(Self::Backward {
                restrictions: restrictions.to_string(),
            }),
            other => Err(ccg_err(format!(
                "invalid CCG direction slash `{other}`; expected `/` or `\\`"
            ))),
        }
    }

    /// Construct a forward (`/`) direction with validated `restrictions`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn forward(restrictions: &str) -> Result<Self> {
        Self::new('/', restrictions)
    }

    /// Construct a backward (`\`) direction with validated `restrictions`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn backward(restrictions: &str) -> Result<Self> {
        Self::new('\\', restrictions)
    }

    /// Return `true` for forward (`/`).
    pub fn is_forward(&self) -> bool {
        matches!(self, Self::Forward { .. })
    }

    /// Return `true` for backward (`\`).
    pub fn is_backward(&self) -> bool {
        matches!(self, Self::Backward { .. })
    }

    /// Return `'/'` or `'\\'`.
    pub fn dir_char(&self) -> char {
        match self {
            Self::Forward { .. } => '/',
            Self::Backward { .. } => '\\',
        }
    }

    /// Borrow the restriction string.
    pub fn restrictions(&self) -> &str {
        match self {
            Self::Forward { restrictions } | Self::Backward { restrictions } => restrictions,
        }
    }

    /// Return `true` when this direction carries a variable restriction (`"_"`).
    pub fn is_variable(&self) -> bool {
        self.restrictions() == "_"
    }

    /// Return `true` when composition is permitted (`','` absent).
    pub fn can_compose(&self) -> bool {
        !self.restrictions().contains(',')
    }

    /// Return `true` when permuting/crossed combinators are permitted (`'.'` absent).
    pub fn can_cross(&self) -> bool {
        !self.restrictions().contains('.')
    }

    /// Reverse `/` <-> `\` while preserving restrictions.
    pub fn negate(&self) -> Self {
        match self {
            Self::Forward { restrictions } => Self::Backward {
                restrictions: restrictions.clone(),
            },
            Self::Backward { restrictions } => Self::Forward {
                restrictions: restrictions.clone(),
            },
        }
    }

    /// Attempt to unify `self` with `other`, returning any variable-direction substitution.
    pub fn can_unify(&self, other: &Self) -> Option<Vec<CcgSubst>> {
        if other.is_variable() {
            Some(vec![CcgSubst::Dir(self.restrictions().to_string())])
        } else if self.is_variable() {
            Some(vec![CcgSubst::Dir(other.restrictions().to_string())])
        } else if self.restrictions() == other.restrictions() {
            Some(Vec::new())
        } else {
            None
        }
    }

    /// Apply direction substitutions when `self` has a variable restriction (`"_"`).
    pub fn substitute(&self, subs: &[CcgSubst]) -> Self {
        if !self.is_variable() {
            return self.clone();
        }
        for sub in subs {
            if let CcgSubst::Dir(restrs) = sub {
                return match self {
                    Self::Forward { .. } => Self::Forward {
                        restrictions: restrs.clone(),
                    },
                    Self::Backward { .. } => Self::Backward {
                        restrictions: restrs.clone(),
                    },
                };
            }
        }
        self.clone()
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.dir_char(), self.restrictions())
    }
}

fn validate_restrictions(restrictions: &str) -> Result<()> {
    if restrictions.is_empty() {
        return Ok(());
    }
    if restrictions == "_" {
        return Ok(());
    }
    if restrictions.contains('_') {
        return Err(ccg_err(format!(
            "invalid CCG modality restrictions `{restrictions}`: `_` cannot be combined with other modifiers"
        )));
    }
    if restrictions.len() > 2 || !restrictions.chars().all(|c| c == '.' || c == ',') {
        return Err(ccg_err(format!(
            "invalid CCG modality restrictions `{restrictions}`"
        )));
    }
    Ok(())
}

// DD:DQ-16 — Mark extensible CcgSubst enum #[non_exhaustive].
/// Substitution binding produced by CCG category or direction unification.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CcgSubst {
    /// Replace category variable `id` with `category`.
    Var(usize, CcgCategory),
    /// Replace variable direction restriction `"_"` with concrete `restrictions`.
    Dir(String),
}

// DD:DQ-16 — Mark extensible CcgCategory enum #[non_exhaustive].
// DD:DQ-134 — Value-owned CCG category without global mutable CCGVar._maxID state.
/// Combinatory Categorial Grammar category (`Primitive`, `Functional`, or `Var`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CcgCategory {
    /// Atomic category with optional morphological subscripts (e.g., `NP`, `VP['ing']`).
    Primitive {
        /// Base category name.
        name: String,
        /// Morphological subscript restrictions.
        restrictions: Vec<String>,
    },
    /// Function category `(res dir arg)` (e.g., `(S\NP)`).
    Functional {
        /// Result category returned after consuming `arg`.
        res: Box<CcgCategory>,
        /// Argument category expected on the side indicated by `dir`.
        arg: Box<CcgCategory>,
        /// Slash direction and modality restrictions.
        dir: Direction,
    },
    /// Polymorphic category variable (e.g., `_var0` for conjunctions).
    Var {
        /// Local deterministic variable identifier.
        id: usize,
        /// When `true`, this variable may unify only with primitive categories.
        prim_only: bool,
    },
}

impl CcgCategory {
    /// Construct a primitive category with optional morphological `restrictions`.
    pub fn primitive(name: impl Into<String>, restrictions: Vec<String>) -> Self {
        Self::Primitive {
            name: name.into(),
            restrictions,
        }
    }

    /// Construct a functional category `(res dir arg)`.
    pub fn functional(res: CcgCategory, arg: CcgCategory, dir: Direction) -> Self {
        Self::Functional {
            res: Box::new(res),
            arg: Box::new(arg),
            dir,
        }
    }

    /// Construct a category variable with explicit deterministic `id`.
    pub fn var(id: usize, prim_only: bool) -> Self {
        Self::Var { id, prim_only }
    }

    /// Return `true` if this category is [`CcgCategory::Primitive`].
    pub fn is_primitive(&self) -> bool {
        matches!(self, Self::Primitive { .. })
    }

    /// Return `true` if this category is [`CcgCategory::Functional`].
    pub fn is_function(&self) -> bool {
        matches!(self, Self::Functional { .. })
    }

    /// Return `true` if this category is [`CcgCategory::Var`].
    pub fn is_var(&self) -> bool {
        matches!(self, Self::Var { .. })
    }

    /// Compute the syntactic nesting depth of this category (primitive/var = `0`).
    pub fn depth(&self) -> usize {
        match self {
            Self::Primitive { .. } | Self::Var { .. } => 0,
            Self::Functional { res, arg, .. } => 1 + res.depth().max(arg.depth()),
        }
    }

    /// Apply substitutions `subs` recursively while enforcing `max_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn substitute(&self, subs: &[CcgSubst], max_depth: usize) -> Result<Self> {
        let out = self.substitute_inner(subs, 0, max_depth)?;
        if out.depth() > max_depth {
            return Err(ccg_err(format!(
                "CCG category depth ({}) exceeds max_ccg_cat_depth ({max_depth})",
                out.depth()
            )));
        }
        Ok(out)
    }

    fn substitute_inner(&self, subs: &[CcgSubst], depth: usize, max_depth: usize) -> Result<Self> {
        if depth > max_depth {
            return Err(ccg_err(format!(
                "CCG category substitution exceeded max_ccg_cat_depth ({max_depth})"
            )));
        }
        match self {
            Self::Primitive { .. } => Ok(self.clone()),
            Self::Var { id, .. } => {
                for sub in subs {
                    if let CcgSubst::Var(vid, replacement) = sub
                        && vid == id
                    {
                        return Ok(replacement.clone());
                    }
                }
                Ok(self.clone())
            }
            Self::Functional { res, arg, dir } => {
                let sub_res = res.substitute_inner(subs, depth + 1, max_depth)?;
                let sub_arg = arg.substitute_inner(subs, depth + 1, max_depth)?;
                let sub_dir = dir.substitute(subs);
                Ok(Self::functional(sub_res, sub_arg, sub_dir))
            }
        }
    }

    /// Determine whether `self` can unify with `other`, returning required substitutions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn can_unify(&self, other: &Self, max_depth: usize) -> Result<Option<Vec<CcgSubst>>> {
        self.can_unify_inner(other, 0, max_depth)
    }

    fn can_unify_inner(
        &self,
        other: &Self,
        depth: usize,
        max_depth: usize,
    ) -> Result<Option<Vec<CcgSubst>>> {
        if depth > max_depth {
            return Err(ccg_err(format!(
                "CCG category unification exceeded max_ccg_cat_depth ({max_depth})"
            )));
        }
        match self {
            Self::Var { id, prim_only } => {
                if other.is_primitive() || !prim_only {
                    Ok(Some(vec![CcgSubst::Var(*id, other.clone())]))
                } else {
                    Ok(None)
                }
            }
            Self::Primitive { name, restrictions } => {
                let Self::Primitive {
                    name: other_name,
                    restrictions: other_restrs,
                } = other
                else {
                    return Ok(None);
                };
                if name != other_name {
                    return Ok(None);
                }
                for r in restrictions {
                    if !other_restrs.contains(r) {
                        return Ok(None);
                    }
                }
                Ok(Some(Vec::new()))
            }
            Self::Functional { res, arg, dir } => {
                if let Self::Var { id, prim_only } = other {
                    if !prim_only {
                        return Ok(Some(vec![CcgSubst::Var(*id, self.clone())]));
                    }
                    return Ok(None);
                }
                let Self::Functional {
                    res: other_res,
                    arg: other_arg,
                    dir: other_dir,
                } = other
                else {
                    return Ok(None);
                };
                let Some(sa) = res.can_unify_inner(other_res, depth + 1, max_depth)? else {
                    return Ok(None);
                };
                let Some(sd) = dir.can_unify(other_dir) else {
                    return Ok(None);
                };
                let mut base_subs = sa;
                base_subs.extend(sd);

                let arg_sub = arg.substitute(&base_subs, max_depth)?;
                let other_arg_sub = other_arg.substitute(&base_subs, max_depth)?;
                let Some(sb) = arg_sub.can_unify_inner(&other_arg_sub, depth + 1, max_depth)?
                else {
                    return Ok(None);
                };
                base_subs.extend(sb);
                Ok(Some(base_subs))
            }
        }
    }
}

impl fmt::Display for CcgCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Primitive { name, restrictions } => {
                if restrictions.is_empty() {
                    f.write_str(name)
                } else {
                    write!(f, "{name}[")?;
                    for (idx, r) in restrictions.iter().enumerate() {
                        if idx > 0 {
                            f.write_str(",")?;
                        }
                        write!(f, "'{r}'")?;
                    }
                    f.write_str("]")
                }
            }
            Self::Functional { res, arg, dir } => write!(f, "({res}{dir}{arg})"),
            Self::Var { id, .. } => write!(f, "_var{id}"),
        }
    }
}
