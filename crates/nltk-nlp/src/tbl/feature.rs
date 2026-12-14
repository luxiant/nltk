//! Transformation-based learning feature definitions (`Feature`, `FeatureKind`).

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use std::hash::{Hash, Hasher};

use nltk_resf_infra::{NltkError, Result};

use crate::limits::DEFAULT_MAX_TAG_SENTENCE_LEN;

// DD:DQ-16 — Mark extensible domain enums as #[non_exhaustive].
// DD:DQ-103 — Represent TBL token property extractors via a value-owned FeatureKind enum.
/// Property extracted from a tagged token by a [`Feature`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FeatureKind {
    /// Extract the surface word text (`tokens[i].0`).
    Word,
    /// Extract the assigned tag (`tokens[i].1`).
    Pos,
}

impl FeatureKind {
    /// Return the NLTK property display name (`"Word"` or `"Pos"`).
    pub const fn property_name(self) -> &'static str {
        match self {
            Self::Word => "Word",
            Self::Pos => "Pos",
        }
    }

    /// Extract the property value at `index` in `tokens`, or `None` if `index` is out of bounds
    /// or the token carries no POS tag for [`FeatureKind::Pos`].
    pub fn extract_property(
        self,
        tokens: &[(String, Option<String>)],
        index: usize,
    ) -> Option<String> {
        let (word, tag) = tokens.get(index)?;
        match self {
            Self::Word => Some(word.clone()),
            Self::Pos => tag.clone(),
        }
    }
}

impl PartialOrd for FeatureKind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FeatureKind {
    fn cmp(&self, other: &Self) -> Ordering {
        self.property_name().cmp(other.property_name())
    }
}

// DD:F-3 — Value-owned, Send + Sync TBL feature with normalized sorted offsets.
// DD:DQ-103 — Implement Feature with positions, optional contiguous end bound, and expand/set ops.
/// Combination of a [`FeatureKind`] and a sorted set of relative token offsets.
#[derive(Debug, Clone)]
pub struct Feature {
    /// Property extracted from each candidate offset.
    pub kind: FeatureKind,
    /// Sorted, deduplicated relative token positions checked by this feature.
    pub positions: Vec<isize>,
    /// Inclusive upper endpoint when constructed from a contiguous range `[start, end]`.
    pub end: Option<isize>,
}

impl Feature {
    /// Construct a [`Feature`] from a [`FeatureKind`] and relative `positions`.
    ///
    /// Positions are deduplicated and sorted ascending. Returns [`NltkError::InvalidArgument`]
    /// if `positions` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(kind: FeatureKind, positions: Vec<isize>) -> Result<Self> {
        if positions.is_empty() {
            return Err(NltkError::invalid_argument(
                "positions",
                "feature positions must not be empty",
            ));
        }
        let unique: BTreeSet<isize> = positions.into_iter().collect();
        let sorted: Vec<isize> = unique.into_iter().collect();
        Ok(Self {
            kind,
            positions: sorted,
            end: None,
        })
    }

    /// Construct a [`Feature`] over the inclusive contiguous range `[start, end]`.
    ///
    /// Returns [`NltkError::InvalidArgument`] when `start > end` or the span exceeds
    /// [`DEFAULT_MAX_TAG_SENTENCE_LEN`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn range(kind: FeatureKind, start: isize, end: isize) -> Result<Self> {
        if start > end {
            return Err(NltkError::invalid_argument(
                "end",
                format!("illegal interval specification: (start={start}, end={end})"),
            ));
        }
        let span = end
            .checked_sub(start)
            .and_then(|d| usize::try_from(d).ok())
            .and_then(|d| d.checked_add(1));
        let Some(len) = span else {
            return Err(NltkError::invalid_argument(
                "end",
                "feature range span overflows usize",
            ));
        };
        if len > DEFAULT_MAX_TAG_SENTENCE_LEN {
            return Err(NltkError::invalid_argument(
                "end",
                format!("feature range span {len} exceeds maximum {DEFAULT_MAX_TAG_SENTENCE_LEN}"),
            ));
        }
        let positions: Vec<isize> = (start..=end).collect();
        Ok(Self {
            kind,
            positions,
            end: Some(end),
        })
    }

    /// Convenience constructor for a [`FeatureKind::Word`] feature.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn word(positions: Vec<isize>) -> Result<Self> {
        Self::new(FeatureKind::Word, positions)
    }

    /// Convenience constructor for a [`FeatureKind::Pos`] feature.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn pos(positions: Vec<isize>) -> Result<Self> {
        Self::new(FeatureKind::Pos, positions)
    }

    /// Convenience constructor for a contiguous [`FeatureKind::Word`] range `[start, end]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn word_range(start: isize, end: isize) -> Result<Self> {
        Self::range(FeatureKind::Word, start, end)
    }

    /// Convenience constructor for a contiguous [`FeatureKind::Pos`] range `[start, end]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn pos_range(start: isize, end: isize) -> Result<Self> {
        Self::range(FeatureKind::Pos, start, end)
    }

    /// Return the property display name (`"Word"` or `"Pos"`).
    pub const fn property_name(&self) -> &'static str {
        self.kind.property_name()
    }

    /// Return the sorted relative positions inspected by this feature.
    pub fn positions(&self) -> &[isize] {
        &self.positions
    }

    /// Generate features across every sliding window in `starts` for each length in `winlens`.
    ///
    /// Matches NLTK's `Feature.expand(starts, winlens, excludezero=...)`. Rejects non-positive
    /// (`0`) window lengths with [`NltkError::InvalidArgument`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn expand(
        kind: FeatureKind,
        starts: &[isize],
        winlens: &[usize],
        exclude_zero: bool,
    ) -> Result<Vec<Self>> {
        if winlens.contains(&0) {
            return Err(NltkError::invalid_argument(
                "winlens",
                "window lengths must all be strictly positive",
            ));
        }
        let mut out = Vec::new();
        for &w in winlens {
            if w > starts.len() {
                continue;
            }
            for i in 0..=(starts.len() - w) {
                let slice = &starts[i..i + w];
                if exclude_zero && slice.contains(&0) {
                    continue;
                }
                out.push(Self::new(kind, slice.to_vec())?);
            }
        }
        Ok(out)
    }

    /// Return `true` when `self` and `other` share the same [`FeatureKind`] and
    /// `self.positions` is a superset of `other.positions`.
    pub fn is_superset(&self, other: &Self) -> bool {
        if self.kind != other.kind {
            return false;
        }
        other
            .positions
            .iter()
            .all(|pos| self.positions.binary_search(pos).is_ok())
    }

    /// Return `true` when `self` and `other` share the same [`FeatureKind`] and
    /// have at least one overlapping relative position.
    pub fn intersects(&self, other: &Self) -> bool {
        if self.kind != other.kind {
            return false;
        }
        other
            .positions
            .iter()
            .any(|pos| self.positions.binary_search(pos).is_ok())
    }

    /// Extract the feature property at `index + offset`, returning `None` safely if out of bounds.
    pub fn extract_at_offset(
        &self,
        tokens: &[(String, Option<String>)],
        index: usize,
        offset: isize,
    ) -> Option<Option<String>> {
        let target = index.checked_add_signed(offset)?;
        if target >= tokens.len() {
            return None;
        }
        Some(self.kind.extract_property(tokens, target))
    }
}

impl PartialEq for Feature {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.positions == other.positions
    }
}

impl Eq for Feature {}

impl PartialOrd for Feature {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Feature {
    fn cmp(&self, other: &Self) -> Ordering {
        self.kind
            .cmp(&other.kind)
            .then_with(|| self.positions.cmp(&other.positions))
    }
}

impl Hash for Feature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.positions.hash(state);
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}([", self.property_name())?;
        for (idx, pos) in self.positions.iter().enumerate() {
            if idx > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{pos}")?;
        }
        write!(f, "])")
    }
}
