//! Unicode character-level string distances, set similarity distances,
//! Jaro/Jaro-Winkler similarity, and sandboxed custom distance tables.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};

/// Default maximum input length (in Unicode scalar values) accepted by super-linear
/// two-string distance and similarity functions (aligned with CVE-2026-12926 / CWE-407).
// DD:DQ-60 — Named upper-bound constant preventing quadratic CPU/memory exhaustion.
// DD:DQ-63 — Cap edit distance and Jaro similarity inputs at 2000 Unicode chars by default.
pub const DEFAULT_MAX_EDIT_DISTANCE_LEN: usize = 2000;

/// Configuration for [`edit_distance_with_config`] and [`edit_distance_align_with_config`].
// DD:DQ-16 — Provide Default and builder methods on configuration structs.
// DD:DQ-63 — Configure substitution cost, transpositions, and maximum string length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditDistanceConfig {
    /// Cost of substituting one mismatched character (default `1`).
    pub substitution_cost: usize,
    /// Whether adjacent character transpositions are allowed (default `false`).
    pub transpositions: bool,
    /// Maximum allowed length in Unicode scalar values per input string (default `2000`).
    pub max_len: usize,
}

impl Default for EditDistanceConfig {
    fn default() -> Self {
        Self {
            substitution_cost: 1,
            transpositions: false,
            max_len: DEFAULT_MAX_EDIT_DISTANCE_LEN,
        }
    }
}

impl EditDistanceConfig {
    /// Set the substitution cost (default `1`).
    #[must_use]
    pub const fn with_substitution_cost(mut self, substitution_cost: usize) -> Self {
        self.substitution_cost = substitution_cost;
        self
    }

    /// Enable or disable Damerau-Levenshtein transpositions (default `false`).
    #[must_use]
    pub const fn with_transpositions(mut self, transpositions: bool) -> Self {
        self.transpositions = transpositions;
        self
    }

    /// Override the maximum accepted string length in Unicode scalar values.
    #[must_use]
    pub const fn with_max_len(mut self, max_len: usize) -> Self {
        self.max_len = max_len;
        self
    }
}

fn check_len_bound(len1: usize, len2: usize, max_len: usize, func_name: &str) -> Result<()> {
    let longest = len1.max(len2);
    if longest > max_len {
        return Err(NltkError::invalid_argument(
            "s1/s2",
            format!("{func_name}: input length {longest} exceeds maximum allowed length {max_len}"),
        ));
    }
    Ok(())
}

/// Compute the Levenshtein (or Damerau-Levenshtein) edit distance between `s1` and `s2`
/// using default [`EditDistanceConfig`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-63 — Unicode char-level edit_distance with default length and cost bounds.
pub fn edit_distance(s1: &str, s2: &str) -> Result<usize> {
    edit_distance_with_config(s1, s2, EditDistanceConfig::default())
}

/// Compute the edit distance between `s1` and `s2` using explicit [`EditDistanceConfig`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
// DD:DQ-63 — Unicode char-level edit_distance supporting substitution_cost, transpositions, and max_len.
pub fn edit_distance_with_config(s1: &str, s2: &str, config: EditDistanceConfig) -> Result<usize> {
    let c1: Vec<char> = s1.chars().collect();
    let c2: Vec<char> = s2.chars().collect();
    check_len_bound(c1.len(), c2.len(), config.max_len, "edit_distance")?;

    let len1 = c1.len();
    let len2 = c2.len();
    let cols = len2 + 1;
    let mut lev = vec![0usize; (len1 + 1) * cols];
    for i in 0..=len1 {
        lev[i * cols] = i;
    }
    for (j, cell) in lev.iter_mut().enumerate().take(len2 + 1) {
        *cell = j;
    }

    let mut last_left_map: BTreeMap<char, usize> = BTreeMap::new();
    for i in 1..=len1 {
        let mut last_right_buf = 0usize;
        for j in 1..=len2 {
            let last_left = last_left_map.get(&c2[j - 1]).copied().unwrap_or(0);
            let last_right = last_right_buf;
            if c1[i - 1] == c2[j - 1] {
                last_right_buf = j;
            }

            let skip_s1 = lev[(i - 1) * cols + j].saturating_add(1);
            let skip_s2 = lev[i * cols + (j - 1)].saturating_add(1);
            let sub = lev[(i - 1) * cols + (j - 1)].saturating_add(if c1[i - 1] != c2[j - 1] {
                config.substitution_cost
            } else {
                0
            });

            let mut best = skip_s1.min(skip_s2).min(sub);
            if config.transpositions && last_left > 0 && last_right > 0 {
                let trans = lev[(last_left - 1) * cols + (last_right - 1)]
                    .saturating_add(i - last_left)
                    .saturating_add(j - last_right)
                    .saturating_sub(1);
                if trans < best {
                    best = trans;
                }
            }
            lev[i * cols + j] = best;
        }
        last_left_map.insert(c1[i - 1], i);
    }

    Ok(lev[len1 * cols + len2])
}

/// Compute the minimum Levenshtein edit-distance alignment path from `s1` to `s2`
/// using default [`EditDistanceConfig`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-63 — Unicode char-level edit_distance_align with upstream precedence tie-breaking.
pub fn edit_distance_align(s1: &str, s2: &str) -> Result<Vec<(usize, usize)>> {
    edit_distance_align_with_config(s1, s2, EditDistanceConfig::default())
}

/// Compute the minimum Levenshtein alignment path using explicit [`EditDistanceConfig`].
///
/// Transpositions are not supported by alignment backtracing and are rejected if enabled.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
// DD:DQ-63 — Honor Issue #3017 backtrace cost calculation (preferring delete+insert when substitution_cost > 2).
pub fn edit_distance_align_with_config(
    s1: &str,
    s2: &str,
    config: EditDistanceConfig,
) -> Result<Vec<(usize, usize)>> {
    if config.transpositions {
        return Err(NltkError::invalid_argument(
            "transpositions",
            "edit_distance_align does not support transpositions",
        ));
    }
    let c1: Vec<char> = s1.chars().collect();
    let c2: Vec<char> = s2.chars().collect();
    check_len_bound(c1.len(), c2.len(), config.max_len, "edit_distance_align")?;

    let len1 = c1.len();
    let len2 = c2.len();
    let cols = len2 + 1;
    let mut lev = vec![0usize; (len1 + 1) * cols];
    for i in 0..=len1 {
        lev[i * cols] = i;
    }
    for (j, cell) in lev.iter_mut().enumerate().take(len2 + 1) {
        *cell = j;
    }

    for i in 1..=len1 {
        for j in 1..=len2 {
            let skip_s1 = lev[(i - 1) * cols + j].saturating_add(1);
            let skip_s2 = lev[i * cols + (j - 1)].saturating_add(1);
            let sub = lev[(i - 1) * cols + (j - 1)].saturating_add(if c1[i - 1] != c2[j - 1] {
                config.substitution_cost
            } else {
                0
            });
            lev[i * cols + j] = skip_s1.min(skip_s2).min(sub);
        }
    }

    // Backtrace with upstream precedence: 1) diagonal, 2) skip s1, 3) skip s2.
    let mut i = len1;
    let mut j = len2;
    let mut alignment = vec![(i, j)];
    while (i, j) != (0, 0) {
        let diag_cost = if i > 0 && j > 0 {
            let step = if c1[i - 1] == c2[j - 1] {
                0
            } else {
                config.substitution_cost
            };
            Some(lev[(i - 1) * cols + (j - 1)].saturating_add(step))
        } else {
            None
        };
        let up_cost = if i > 0 {
            Some(lev[(i - 1) * cols + j].saturating_add(1))
        } else {
            None
        };
        let left_cost = if j > 0 {
            Some(lev[i * cols + (j - 1)].saturating_add(1))
        } else {
            None
        };

        let mut best_cost = usize::MAX;
        let mut next = (0usize, 0usize);
        if let Some(c) = diag_cost
            && c <= best_cost
        {
            best_cost = c;
            next = (i - 1, j - 1);
        }
        if let Some(c) = up_cost
            && (diag_cost.is_none() || c < best_cost)
        {
            best_cost = c;
            next = (i - 1, j);
        }
        if let Some(c) = left_cost
            && ((diag_cost.is_none() && up_cost.is_none()) || c < best_cost)
        {
            next = (i, j - 1);
        }
        i = next.0;
        j = next.1;
        alignment.push((i, j));
    }

    alignment.reverse();
    Ok(alignment)
}

/// Simple equality distance: `0.0` when `label1 == label2`, `1.0` otherwise.
// DD:DQ-63 — Implement binary_distance matching nltk.metrics.distance.
#[must_use]
pub fn binary_distance<T: PartialEq + ?Sized>(label1: &T, label2: &T) -> f64 {
    if label1 == label2 { 0.0 } else { 1.0 }
}

/// Jaccard set distance: `(|A ∪ B| - |A ∩ B|) / |A ∪ B|`, or `0.0` if both sets are empty.
// DD:DQ-63 — Implement jaccard_distance on deterministic BTreeSet inputs.
#[must_use]
pub fn jaccard_distance<T: Ord>(label1: &BTreeSet<T>, label2: &BTreeSet<T>) -> f64 {
    let union_len = label1.union(label2).count();
    if union_len == 0 {
        return 0.0;
    }
    let inter_len = label1.intersection(label2).count();
    (union_len - inter_len) as f64 / union_len as f64
}

/// Passonneau (2006) MASI set distance accounting for partial multi-label agreement.
// DD:DQ-63 — Implement masi_distance with empty-set parity (0.0).
#[must_use]
pub fn masi_distance<T: Ord>(label1: &BTreeSet<T>, label2: &BTreeSet<T>) -> f64 {
    let union_len = label1.union(label2).count();
    if union_len == 0 {
        return 0.0;
    }
    let inter_len = label1.intersection(label2).count();
    let len1 = label1.len();
    let len2 = label2.len();
    let m = if len1 == len2 && len1 == inter_len {
        1.0
    } else if inter_len == len1.min(len2) {
        2.0 / 3.0
    } else if inter_len > 0 {
        1.0 / 3.0
    } else {
        0.0
    };
    1.0 - (inter_len as f64 / union_len as f64) * m
}

/// Krippendorff's interval distance `(label1 - label2)^2`, rejecting non-finite values.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-60 — Reject non-finite floating-point arguments with NltkError::InvalidArgument.
// DD:DQ-63 — Implement interval_distance.
pub fn interval_distance(label1: f64, label2: f64) -> Result<f64> {
    if !label1.is_finite() || !label2.is_finite() {
        return Err(NltkError::invalid_argument(
            "label1/label2",
            "interval_distance requires finite floating-point values",
        ));
    }
    let diff = label1 - label2;
    let sq = diff * diff;
    if !sq.is_finite() {
        return Err(NltkError::invalid_argument(
            "label1/label2",
            "interval_distance overflowed finite f64 range",
        ));
    }
    Ok(sq)
}

/// Presence similarity indicator for a target label across two label sets:
/// `1.0` if `label` is present in both or absent from both, else `0.0`.
// DD:DQ-63 — Implement presence helper matching nltk.metrics.distance.presence.
#[must_use]
pub fn presence<T: Ord>(label: &T, x: &BTreeSet<T>, y: &BTreeSet<T>) -> f64 {
    if x.contains(label) == y.contains(label) {
        1.0
    } else {
        0.0
    }
}

/// Fractional presence distance for a target label across two label sets.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
// DD:DQ-63 — Implement fractional_presence matching nltk.metrics.distance.fractional_presence.
pub fn fractional_presence<T: Ord>(label: &T, x: &BTreeSet<T>, y: &BTreeSet<T>) -> Result<f64> {
    let in_x = x.contains(label);
    let in_y = y.contains(label);
    match (in_x, in_y) {
        (true, true) => Ok(((1.0 / x.len() as f64) - (1.0 / y.len() as f64)).abs()),
        (false, false) => Ok(0.0),
        (true, false) => Ok((1.0 / x.len() as f64).abs()),
        (false, true) => Ok(1.0 / y.len() as f64),
    }
}

/// Symmetric pairwise distance lookup table parsed from TSV or loaded via `DataFinder`.
// DD:F-3 — Deterministic BTreeMap storage and Send + Sync immutability.
// DD:DQ-63 — Sandboxed custom_distance replacement honoring SafeRoot containment (CWE-22).
#[derive(Debug, Clone)]
pub struct CustomDistance {
    distances: BTreeMap<(String, String), f64>,
}

impl CustomDistance {
    /// Parse a tab-separated `labelA\tlabelB\tdistance` string into a symmetric lookup table.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse_tsv(tsv: &str) -> Result<Self> {
        let mut distances = BTreeMap::new();
        for (idx, raw_line) in tsv.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() != 3 {
                return Err(NltkError::domain(
                    "metrics",
                    format!(
                        "custom_distance line {}: expected 3 tab-separated columns, found {}",
                        idx + 1,
                        parts.len()
                    ),
                ));
            }
            let dist: f64 = parts[2].parse().map_err(|err| {
                NltkError::domain(
                    "metrics",
                    format!(
                        "custom_distance line {}: invalid float '{}': {err}",
                        idx + 1,
                        parts[2]
                    ),
                )
            })?;
            if !dist.is_finite() || dist < 0.0 {
                return Err(NltkError::invalid_argument(
                    "distance",
                    format!(
                        "custom_distance line {}: distance must be finite and non-negative",
                        idx + 1
                    ),
                ));
            }
            let key = canonical_pair(parts[0], parts[1]);
            distances.insert(key, dist);
        }
        Ok(Self { distances })
    }

    /// Load a TSV custom distance table through `DataFinder` (enforcing `SafeRoot` containment).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn load(finder: &DataFinder, resource: &str) -> Result<Self> {
        let text = finder.load_text(resource)?;
        Self::parse_tsv(&text)
    }

    /// Look up the symmetric distance between `label1` and `label2`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn distance(&self, label1: &str, label2: &str) -> Result<f64> {
        let key = canonical_pair(label1, label2);
        self.distances.get(&key).copied().ok_or_else(|| {
            NltkError::domain(
                "metrics",
                format!("custom_distance: missing distance entry for ({label1:?}, {label2:?})"),
            )
        })
    }
}

impl std::str::FromStr for CustomDistance {
    type Err = NltkError;

    // DD:DQ-63 — Standard FromStr entry point delegating to parse_tsv without filesystem access.
    fn from_str(tsv: &str) -> Result<Self> {
        Self::parse_tsv(tsv)
    }
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_owned(), b.to_owned())
    } else {
        (b.to_owned(), a.to_owned())
    }
}

/// Compute the Jaro similarity between `s1` and `s2` with default length cap `2000`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-63 — O(n^2) Jaro similarity with CVE-2026-12926 length cap.
pub fn jaro_similarity(s1: &str, s2: &str) -> Result<f64> {
    jaro_similarity_with_max_len(s1, s2, DEFAULT_MAX_EDIT_DISTANCE_LEN)
}

/// Compute the Jaro similarity between `s1` and `s2` with an explicit character length cap.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
// DD:DQ-63 — Bounded Jaro similarity matching upstream edge cases (empty and single-char strings).
pub fn jaro_similarity_with_max_len(s1: &str, s2: &str, max_len: usize) -> Result<f64> {
    if s1 == s2 {
        return Ok(1.0);
    }
    let c1: Vec<char> = s1.chars().collect();
    let c2: Vec<char> = s2.chars().collect();
    check_len_bound(c1.len(), c2.len(), max_len, "jaro_similarity")?;

    let len1 = c1.len();
    let len2 = c2.len();
    if len1 == 0 || len2 == 0 {
        return Ok(0.0);
    }

    let match_bound = (len1.max(len2) / 2).saturating_sub(1);
    let mut matches = 0usize;
    let mut flagged_1 = Vec::new();
    let mut matched_2 = vec![false; len2];

    for (i, &ch1) in c1.iter().enumerate() {
        let lower = i.saturating_sub(match_bound);
        let upper = (i + match_bound).min(len2 - 1);
        for j in lower..=upper {
            if ch1 == c2[j] && !matched_2[j] {
                matches += 1;
                flagged_1.push(i);
                matched_2[j] = true;
                break;
            }
        }
    }

    if matches == 0 {
        return Ok(0.0);
    }

    let flagged_2: Vec<usize> = matched_2
        .iter()
        .enumerate()
        .filter_map(|(idx, &m)| if m { Some(idx) } else { None })
        .collect();

    let mut transpositions = 0usize;
    for (&i, &j) in flagged_1.iter().zip(flagged_2.iter()) {
        if c1[i] != c2[j] {
            transpositions += 1;
        }
    }

    let m = matches as f64;
    let half_t = (transpositions / 2) as f64;
    Ok((m / len1 as f64 + m / len2 as f64 + (m - half_t) / m) / 3.0)
}

/// Compute the Jaro-Winkler similarity between `s1` and `s2` with scaling factor `p`
/// (typically `0.1`) and maximum prefix length `max_l` (typically `4`), bounded by `2000` chars.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-63 — Jaro-Winkler similarity with finite non-negative p validation and [0.0, 1.0] clamping.
pub fn jaro_winkler_similarity(s1: &str, s2: &str, p: f64, max_l: usize) -> Result<f64> {
    jaro_winkler_similarity_with_max_len(s1, s2, p, max_l, DEFAULT_MAX_EDIT_DISTANCE_LEN)
}

/// Compute the Jaro-Winkler similarity with an explicit character length cap.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
// DD:DQ-63 — Reject non-finite or negative p while preserving upstream max_l=100 parity.
pub fn jaro_winkler_similarity_with_max_len(
    s1: &str,
    s2: &str,
    p: f64,
    max_l: usize,
    max_len: usize,
) -> Result<f64> {
    if !p.is_finite() || p < 0.0 {
        return Err(NltkError::invalid_argument(
            "p",
            "jaro_winkler_similarity scaling factor p must be finite and non-negative",
        ));
    }
    let jaro_sim = jaro_similarity_with_max_len(s1, s2, max_len)?;
    let mut prefix_len = 0usize;
    for (a, b) in s1.chars().zip(s2.chars()) {
        if prefix_len == max_l || a != b {
            break;
        }
        prefix_len += 1;
    }
    let score = jaro_sim + (prefix_len as f64) * p * (1.0 - jaro_sim);
    Ok(score.clamp(0.0, 1.0))
}
