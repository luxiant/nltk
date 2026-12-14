//! CCG binary combinators and standard English combinator rule sets.

use std::fmt;

use nltk_resf_infra::{NltkError, Result};

use crate::ccg::api::CcgCategory;

fn ccg_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("ccg", msg)
}

/// Retrieve the left-most functional category (e.g., `(N\N)/(S/NP)` -> `N\N`).
fn innermost_function(mut categ: &CcgCategory) -> Option<&CcgCategory> {
    if !categ.is_function() {
        return None;
    }
    while let CcgCategory::Functional { res, .. } = categ {
        if res.is_function() {
            categ = res;
        } else {
            return Some(categ);
        }
    }
    None
}

// DD:DQ-16 — Mark extensible CcgRuleKind enum #[non_exhaustive].
// DD:DQ-134 — Represent all 9 standard CCG combinator rules as value-owned enum variants.
/// Directed Combinatory Categorial Grammar combinator rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CcgRuleKind {
    /// Forward function application (`>`): `X/Y Y => X`.
    ForwardApplication,
    /// Backward function application (`<`): `Y X\Y => X`.
    BackwardApplication,
    /// Forward harmonic composition (`>B`): `X/Y Y/Z => X/Z`.
    ForwardComposition,
    /// Backward harmonic composition (`<B`): `Y\Z X\Y => X\Z`.
    BackwardComposition,
    /// Backward crossed composition (`<Bx`): `Y/Z X\Y => X/Z` (primitive `Z`).
    BackwardBx,
    /// Forward substitution (`>S`): `(X/Y)/Z Y/Z => X/Z`.
    ForwardSubstitution,
    /// Backward crossed substitution (`<Sx`): `Y/Z (X\Y)/Z => X/Z`.
    BackwardSx,
    /// Forward type-raising (`>T`): `X => T/(T\X)` in context of `T\X/...`.
    ForwardTypeRaise,
    /// Backward type-raising (`<T`): `X => T\(T/X)` in context of `T/X/...`.
    BackwardTypeRaise,
}

// DD:DQ-134 — Preserve Python NLTK rule-set preset names explicitly on the CCG surface.
/// Forward and backward function application rules (`>`, `<`).
#[allow(non_upper_case_globals)]
pub const ApplicationRuleSet: &[CcgRuleKind] = &[
    CcgRuleKind::ForwardApplication,
    CcgRuleKind::BackwardApplication,
];

/// Forward, backward, and backward-crossed composition rules (`>B`, `<B`, `<Bx`).
#[allow(non_upper_case_globals)]
pub const CompositionRuleSet: &[CcgRuleKind] = &[
    CcgRuleKind::ForwardComposition,
    CcgRuleKind::BackwardComposition,
    CcgRuleKind::BackwardBx,
];

/// Forward and backward-crossed substitution rules (`>S`, `<Sx`).
#[allow(non_upper_case_globals)]
pub const SubstitutionRuleSet: &[CcgRuleKind] =
    &[CcgRuleKind::ForwardSubstitution, CcgRuleKind::BackwardSx];

/// Forward and backward type-raising rules (`>T`, `<T`).
#[allow(non_upper_case_globals)]
pub const TypeRaiseRuleSet: &[CcgRuleKind] = &[
    CcgRuleKind::ForwardTypeRaise,
    CcgRuleKind::BackwardTypeRaise,
];

/// Standard English CCG rule set combining Application, Composition, Substitution, and TypeRaise.
#[allow(non_upper_case_globals)]
pub const DefaultRuleSet: &[CcgRuleKind] = &[
    CcgRuleKind::ForwardApplication,
    CcgRuleKind::BackwardApplication,
    CcgRuleKind::ForwardComposition,
    CcgRuleKind::BackwardComposition,
    CcgRuleKind::BackwardBx,
    CcgRuleKind::ForwardSubstitution,
    CcgRuleKind::BackwardSx,
    CcgRuleKind::ForwardTypeRaise,
    CcgRuleKind::BackwardTypeRaise,
];

impl CcgRuleKind {
    /// Return the short CCG derivation notation (`>`, `<`, `>B`, `<B`, `<Bx`, `>S`, `<S`... ).
    pub fn symbol(&self) -> &'static str {
        match self {
            Self::ForwardApplication => ">",
            Self::BackwardApplication => "<",
            Self::ForwardComposition => ">B",
            Self::BackwardComposition => "<B",
            Self::BackwardBx => "<Bx",
            Self::ForwardSubstitution => ">S",
            Self::BackwardSx => "<Sx",
            Self::ForwardTypeRaise => ">T",
            Self::BackwardTypeRaise => "<T",
        }
    }

    /// Return `true` when this rule is a backward combinator (right edge is primary functor).
    pub fn is_backward(&self) -> bool {
        matches!(
            self,
            Self::BackwardApplication
                | Self::BackwardComposition
                | Self::BackwardBx
                | Self::BackwardSx
                | Self::BackwardTypeRaise
        )
    }

    /// Return `true` when this rule is a unary type-raising rule (`>T` or `<T`).
    pub fn is_type_raise(&self) -> bool {
        matches!(self, Self::ForwardTypeRaise | Self::BackwardTypeRaise)
    }

    /// Return `true` if `left` and `right` satisfy this rule's applicability conditions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn can_combine(
        &self,
        left: &CcgCategory,
        right: &CcgCategory,
        max_depth: usize,
    ) -> Result<bool> {
        Ok(!self.combine(left, right, max_depth)?.is_empty())
    }

    /// Apply this combinator to `(left, right)`, returning resulting categories while enforcing
    /// `max_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn combine(
        &self,
        left: &CcgCategory,
        right: &CcgCategory,
        max_depth: usize,
    ) -> Result<Vec<CcgCategory>> {
        let mut results = Vec::new();
        match self {
            Self::ForwardApplication => {
                if let CcgCategory::Functional { res, arg, dir } = left
                    && dir.is_forward()
                    && let Some(subs) = arg.can_unify(right, max_depth)?
                {
                    results.push(res.substitute(&subs, max_depth)?);
                }
            }
            Self::BackwardApplication => {
                if let CcgCategory::Functional { res, arg, dir } = right
                    && dir.is_backward()
                    && let Some(subs) = arg.can_unify(left, max_depth)?
                {
                    results.push(res.substitute(&subs, max_depth)?);
                }
            }
            Self::ForwardComposition => {
                if let (
                    CcgCategory::Functional {
                        res: f_res,
                        arg: f_arg,
                        dir: f_dir,
                    },
                    CcgCategory::Functional {
                        res: a_res,
                        arg: a_arg,
                        dir: a_dir,
                    },
                ) = (left, right)
                    && f_dir.is_forward()
                    && f_dir.can_compose()
                    && a_dir.can_compose()
                    && let Some(subs) = f_arg.can_unify(a_res, max_depth)?
                {
                    let cat = CcgCategory::functional(
                        f_res.substitute(&subs, max_depth)?,
                        a_arg.substitute(&subs, max_depth)?,
                        a_dir.clone(),
                    );
                    check_depth(&cat, max_depth)?;
                    results.push(cat);
                }
            }
            Self::BackwardComposition => {
                if let (
                    CcgCategory::Functional {
                        res: a_res,
                        arg: a_arg,
                        dir: a_dir,
                    },
                    CcgCategory::Functional {
                        res: f_res,
                        arg: f_arg,
                        dir: f_dir,
                    },
                ) = (left, right)
                    && f_dir.is_backward()
                    && f_dir.can_compose()
                    && a_dir.can_compose()
                    && let Some(subs) = f_arg.can_unify(a_res, max_depth)?
                {
                    let cat = CcgCategory::functional(
                        f_res.substitute(&subs, max_depth)?,
                        a_arg.substitute(&subs, max_depth)?,
                        a_dir.clone(),
                    );
                    check_depth(&cat, max_depth)?;
                    results.push(cat);
                }
            }
            Self::BackwardBx => {
                if let (
                    CcgCategory::Functional {
                        res: a_res,
                        arg: a_arg,
                        dir: a_dir,
                    },
                    CcgCategory::Functional {
                        res: f_res,
                        arg: f_arg,
                        dir: f_dir,
                    },
                ) = (left, right)
                    && a_dir.is_forward()
                    && f_dir.is_backward()
                    && (a_dir.can_cross() || !f_dir.can_cross())
                    && a_arg.is_primitive()
                    && f_dir.can_compose()
                    && a_dir.can_compose()
                    && let Some(subs) = f_arg.can_unify(a_res, max_depth)?
                {
                    let cat = CcgCategory::functional(
                        f_res.substitute(&subs, max_depth)?,
                        a_arg.substitute(&subs, max_depth)?,
                        a_dir.clone(),
                    );
                    check_depth(&cat, max_depth)?;
                    results.push(cat);
                }
            }
            Self::ForwardSubstitution => {
                if let (
                    CcgCategory::Functional {
                        res: f_res,
                        arg: f_arg,
                        dir: f_dir,
                    },
                    CcgCategory::Functional {
                        res: a_res,
                        arg: a_arg,
                        dir: a_dir,
                    },
                ) = (left, right)
                    && f_dir.is_forward()
                    && a_dir.is_forward()
                    && f_arg.is_primitive()
                    && f_dir.can_compose()
                    && a_dir.can_compose()
                    && let CcgCategory::Functional {
                        res: inner_res,
                        arg: inner_arg,
                        dir: inner_dir,
                    } = f_res.as_ref()
                    && inner_dir.is_forward()
                    && inner_arg == a_res
                    && f_arg == a_arg
                {
                    let cat = CcgCategory::functional(
                        (**inner_res).clone(),
                        (**a_arg).clone(),
                        a_dir.clone(),
                    );
                    check_depth(&cat, max_depth)?;
                    results.push(cat);
                }
            }
            Self::BackwardSx => {
                if let (
                    CcgCategory::Functional {
                        res: a_res,
                        arg: a_arg,
                        dir: a_dir,
                    },
                    CcgCategory::Functional {
                        res: f_res,
                        arg: f_arg,
                        dir: f_dir,
                    },
                ) = (left, right)
                    && (a_dir.can_cross() || !f_dir.can_cross())
                    && a_dir.is_forward()
                    && f_dir.is_forward()
                    && f_arg.is_primitive()
                    && f_dir.can_compose()
                    && a_dir.can_compose()
                    && let CcgCategory::Functional {
                        res: inner_res,
                        arg: inner_arg,
                        dir: inner_dir,
                    } = f_res.as_ref()
                    && inner_dir.is_backward()
                    && inner_arg == a_res
                    && f_arg == a_arg
                {
                    let cat = CcgCategory::functional(
                        (**inner_res).clone(),
                        (**a_arg).clone(),
                        a_dir.clone(),
                    );
                    check_depth(&cat, max_depth)?;
                    results.push(cat);
                }
            }
            Self::ForwardTypeRaise => {
                if left.is_primitive()
                    && let CcgCategory::Functional { res: r_res, .. } = right
                    && r_res.is_function()
                    && let Some(CcgCategory::Functional {
                        res: inner_res,
                        arg: inner_arg,
                        dir: inner_dir,
                    }) = innermost_function(right)
                    && inner_dir.is_backward()
                    && inner_res.is_primitive()
                    && let Some(subs) = left.can_unify(inner_arg, max_depth)?
                {
                    let xcat = inner_res.substitute(&subs, max_depth)?;
                    let inner =
                        CcgCategory::functional(xcat.clone(), left.clone(), inner_dir.clone());
                    let raised = CcgCategory::functional(xcat, inner, inner_dir.negate());
                    check_depth(&raised, max_depth)?;
                    results.push(raised);
                }
            }
            Self::BackwardTypeRaise => {
                if right.is_primitive()
                    && let CcgCategory::Functional { res: l_res, .. } = left
                    && l_res.is_function()
                    && let Some(CcgCategory::Functional {
                        res: inner_res,
                        arg: inner_arg,
                        dir: inner_dir,
                    }) = innermost_function(left)
                    && inner_dir.is_forward()
                    && inner_res.is_primitive()
                    && let Some(subs) = right.can_unify(inner_arg, max_depth)?
                {
                    let xcat = inner_res.substitute(&subs, max_depth)?;
                    let inner =
                        CcgCategory::functional(xcat.clone(), right.clone(), inner_dir.clone());
                    let raised = CcgCategory::functional(xcat, inner, inner_dir.negate());
                    check_depth(&raised, max_depth)?;
                    results.push(raised);
                }
            }
        }
        Ok(results)
    }
}

fn check_depth(cat: &CcgCategory, max_depth: usize) -> Result<()> {
    let d = cat.depth();
    if d > max_depth {
        return Err(ccg_err(format!(
            "combined CCG category depth ({d}) exceeds max_ccg_cat_depth ({max_depth})"
        )));
    }
    Ok(())
}

impl fmt::Display for CcgRuleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}
