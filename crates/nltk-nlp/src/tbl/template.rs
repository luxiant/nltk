//! Transformation-based learning templates (`Template`) without global mutable state.

use std::collections::BTreeSet;
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::tbl::feature::Feature;
use crate::tbl::rule::TagRule;

// DD:F-3 — Eliminate NLTK's global mutable Template.ALLTEMPLATES registry in favor of value-owned IDs.
// DD:DQ-103 — Implement Template candidate rule generation, neighborhood calculation, and bounded expand.
/// Parameterized TBL template generating candidate [`TagRule`] instances from a list of [`Feature`]s.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Template {
    /// Deterministic identifier for this template (for example, `"000"`).
    pub id: String,
    /// Independent features combined by Cartesian product when proposing rules.
    pub features: Vec<Feature>,
}

impl Template {
    /// Construct a new [`Template`] with an unassigned (`""`) identifier.
    ///
    /// Returns [`NltkError::InvalidArgument`] if `features` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(features: Vec<Feature>) -> Result<Self> {
        Self::with_id("", features)
    }

    /// Construct a new [`Template`] with an explicit identifier `id`.
    ///
    /// Returns [`NltkError::InvalidArgument`] if `features` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_id(id: impl Into<String>, features: Vec<Feature>) -> Result<Self> {
        if features.is_empty() {
            return Err(NltkError::invalid_argument(
                "features",
                "template must contain at least one feature",
            ));
        }
        Ok(Self {
            id: id.into(),
            features,
        })
    }

    /// Return this template's identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Return a cloned template with `id` assigned.
    pub fn with_assigned_id(&self, id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            features: self.features.clone(),
        }
    }

    /// Return the slice of features in this template.
    pub fn features(&self) -> &[Feature] {
        &self.features
    }

    /// Generate all candidate [`TagRule`]s that would change `tokens[index]` to `correct_tag`.
    ///
    /// Returns an empty vector if `index` is out of bounds or the token already carries
    /// `correct_tag`.
    pub fn applicable_rules(
        &self,
        tokens: &[(String, Option<String>)],
        index: usize,
        correct_tag: Option<&str>,
    ) -> Vec<TagRule> {
        let Some((_, current_tag)) = tokens.get(index) else {
            return Vec::new();
        };
        if current_tag.as_deref() == correct_tag {
            return Vec::new();
        }

        let mut per_feature: Vec<Vec<(Feature, Option<String>)>> =
            Vec::with_capacity(self.features.len());
        for feature in &self.features {
            let mut opts = Vec::new();
            for &offset in feature.positions() {
                if let Some(value) = feature.extract_at_offset(tokens, index, offset) {
                    opts.push((feature.clone(), value));
                }
            }
            if opts.is_empty() {
                return Vec::new();
            }
            per_feature.push(opts);
        }

        let mut combos: Vec<Vec<(Feature, Option<String>)>> = vec![Vec::new()];
        for opts in &per_feature {
            let mut next = Vec::with_capacity(combos.len().saturating_mul(opts.len()));
            for prefix in &combos {
                for item in opts {
                    let mut extended = prefix.clone();
                    extended.push(item.clone());
                    next.push(extended);
                }
            }
            combos = next;
        }

        combos
            .into_iter()
            .map(|conditions| {
                TagRule::new(
                    self.id.clone(),
                    current_tag.clone(),
                    correct_tag.map(str::to_owned),
                    conditions,
                )
            })
            .collect()
    }

    /// Return the set of token indices `i` in `0..seq_len` whose candidate rules can depend on
    /// the token at `index`.
    pub fn get_neighborhood(&self, seq_len: usize, index: usize) -> BTreeSet<usize> {
        let mut neighborhood = BTreeSet::new();
        if index >= seq_len {
            return neighborhood;
        }
        neighborhood.insert(index);

        let mut min_pos: isize = 0;
        let mut max_pos: isize = 0;
        for feat in &self.features {
            for &p in feat.positions() {
                if p < min_pos {
                    min_pos = p;
                }
                if p > max_pos {
                    max_pos = p;
                }
            }
        }

        let start = index.saturating_add_signed(-max_pos);
        let end_excl = index
            .saturating_add_signed(-min_pos)
            .saturating_add(1)
            .min(seq_len);
        for i in start..end_excl {
            neighborhood.insert(i);
        }
        neighborhood
    }

    /// Mass-generate templates from combinations of `feature_lists`, filtering redundant
    /// superset/intersecting feature picks and enforcing [`NlpLimits::max_templates`].
    ///
    /// When `combinations` is `None`, all subset sizes `1..=feature_lists.len()` are explored.
    /// Assigned template IDs are deterministic zero-padded strings `"000"`, `"001"`, ...
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn expand(
        feature_lists: &[Vec<Feature>],
        combinations: Option<(usize, usize)>,
        skip_intersecting: bool,
        limits: &NlpLimits,
    ) -> Result<Vec<Self>> {
        limits.validate()?;
        if feature_lists.is_empty() {
            return Ok(Vec::new());
        }
        let (k1, k2) = match combinations {
            None => (1, feature_lists.len()),
            Some((lo, hi)) => {
                if lo == 0 || lo > hi || hi > feature_lists.len() {
                    return Err(NltkError::invalid_argument(
                        "combinations",
                        format!(
                            "invalid combinations range ({lo}, {hi}) for {} feature lists",
                            feature_lists.len()
                        ),
                    ));
                }
                (lo, hi)
            }
        };

        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut templates: Vec<Self> = Vec::new();

        for r in k1..=k2 {
            let mut indices: Vec<usize> = (0..r).collect();
            loop {
                let selected: Vec<&[Feature]> = indices
                    .iter()
                    .map(|&idx| feature_lists[idx].as_slice())
                    .collect();
                expand_product(
                    &selected,
                    0,
                    &mut Vec::with_capacity(r),
                    skip_intersecting,
                    limits.max_templates,
                    &mut seen,
                    &mut templates,
                )?;
                if !next_combination(&mut indices, feature_lists.len()) {
                    break;
                }
            }
        }

        Ok(templates)
    }
}

fn next_combination(indices: &mut [usize], n: usize) -> bool {
    let r = indices.len();
    for i in (0..r).rev() {
        if indices[i] != i + n - r {
            indices[i] += 1;
            for j in (i + 1)..r {
                indices[j] = indices[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

fn expand_product(
    lists: &[&[Feature]],
    depth: usize,
    current: &mut Vec<Feature>,
    skip_intersecting: bool,
    max_templates: usize,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<Template>,
) -> Result<()> {
    if depth == lists.len() {
        for (i, x) in current.iter().enumerate() {
            for (j, y) in current.iter().enumerate() {
                if i != j && (x.is_superset(y) || (skip_intersecting && x.intersects(y))) {
                    return Ok(());
                }
            }
        }
        let mut sorted_pick = current.clone();
        sorted_pick.sort();
        let candidate = Template::with_id("", sorted_pick)?;
        let key = candidate.to_string();
        if seen.insert(key) {
            if out.len() >= max_templates {
                return Err(NltkError::invalid_argument(
                    "max_templates",
                    format!("expanded templates exceed limit of {max_templates}"),
                ));
            }
            let assigned_id = format!("{:03}", out.len());
            out.push(candidate.with_assigned_id(assigned_id));
        }
        return Ok(());
    }

    for feat in lists[depth] {
        current.push(feat.clone());
        expand_product(
            lists,
            depth + 1,
            current,
            skip_intersecting,
            max_templates,
            seen,
            out,
        )?;
        current.pop();
    }
    Ok(())
}

impl fmt::Display for Template {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Template(")?;
        for (idx, feat) in self.features.iter().enumerate() {
            if idx > 0 {
                write!(f, ",")?;
            }
            write!(f, "{feat}")?;
        }
        write!(f, ")")
    }
}
