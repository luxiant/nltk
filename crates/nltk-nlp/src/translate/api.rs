//! Core statistical machine translation data structures: [`Alignment`], [`AlignedSent`],
//! [`PhraseTable`], and [`PhraseTableEntry`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

// DD:F-3 — Use sparse BTreeMap indexing in Alignment to eliminate CWE-770 / CVE-2026-12837 dense allocation DoS.
// DD:DQ-115 — Implement immutable deterministic Alignment supporting NULL-target pairs (`Option<usize>`).
/// Immutable word-level alignment between two sequences represented as `(left_idx, Option<right_idx>)` pairs.
///
/// `None` as the target index denotes an unaligned word (aligned to the NULL token).
/// Pairs are stored deterministically in a `BTreeSet` where `(i, None)` sorts before `(i, Some(j))`,
/// matching Python NLTK's `_pair_key`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct Alignment {
    pairs: BTreeSet<(usize, Option<usize>)>,
    index: BTreeMap<usize, Vec<(usize, Option<usize>)>>,
}

impl Alignment {
    /// Construct an [`Alignment`] from an iterator of `(left_idx, Option<right_idx>)` pairs.
    pub fn new(pairs: impl IntoIterator<Item = (usize, Option<usize>)>) -> Self {
        let pair_set: BTreeSet<(usize, Option<usize>)> = pairs.into_iter().collect();
        let mut index: BTreeMap<usize, Vec<(usize, Option<usize>)>> = BTreeMap::new();
        for &pair in &pair_set {
            index.entry(pair.0).or_default().push(pair);
        }
        Self {
            pairs: pair_set,
            index,
        }
    }

    /// Construct an [`Alignment`] from concrete `(left_idx, right_idx)` pairs.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (usize, usize)>) -> Self {
        Self::new(pairs.into_iter().map(|(i, j)| (i, Some(j))))
    }

    /// Parse a GIZA-formatted alignment string such as `"0-0 2-1 9-2"`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_string(s: &str) -> Result<Self> {
        if s.contains('\0') {
            return Err(NltkError::invalid_argument(
                "s",
                "GIZA alignment string cannot contain NUL bytes",
            ));
        }
        let mut pairs = Vec::new();
        for token in s.split_whitespace() {
            let mut parts = token.split('-');
            let Some(left_str) = parts.next() else {
                return Err(NltkError::invalid_argument(
                    "s",
                    format!("malformed GIZA pair `{token}`"),
                ));
            };
            let Some(right_str) = parts.next() else {
                return Err(NltkError::invalid_argument(
                    "s",
                    format!("malformed GIZA pair `{token}`: missing `-` separator"),
                ));
            };
            if parts.next().is_some()
                || left_str.is_empty()
                || right_str.is_empty()
                || !left_str.bytes().all(|b| b.is_ascii_digit())
                || !right_str.bytes().all(|b| b.is_ascii_digit())
            {
                return Err(NltkError::invalid_argument(
                    "s",
                    format!("malformed GIZA pair `{token}`"),
                ));
            }
            let left: usize = left_str.parse().map_err(|_| {
                NltkError::invalid_argument(
                    "s",
                    format!("GIZA left index `{left_str}` out of usize range"),
                )
            })?;
            let right: usize = right_str.parse().map_err(|_| {
                NltkError::invalid_argument(
                    "s",
                    format!("GIZA right index `{right_str}` out of usize range"),
                )
            })?;
            pairs.push((left, Some(right)));
        }
        Ok(Self::new(pairs))
    }

    /// Return the sorted set of alignment pairs.
    #[must_use]
    pub fn pairs(&self) -> &BTreeSet<(usize, Option<usize>)> {
        &self.pairs
    }

    /// Return the number of alignment pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Return `true` when the alignment contains no pairs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Look up all alignment pairs originating at `left_index` (empty slice if none).
    #[must_use]
    pub fn get(&self, left_index: usize) -> &[(usize, Option<usize>)] {
        self.index.get(&left_index).map_or(&[], Vec::as_slice)
    }

    /// Return the inverted alignment, dropping NULL-target (`None`) pairs.
    #[must_use]
    pub fn invert(&self) -> Self {
        Self::new(
            self.pairs
                .iter()
                .filter_map(|&(i, j_opt)| j_opt.map(|j| (j, Some(i)))),
        )
    }

    /// Compute the sorted unique target indices mapped from `positions` (or all positions when `None`).
    #[must_use]
    pub fn range(&self, positions: Option<&[usize]>) -> Vec<usize> {
        let mut image = BTreeSet::new();
        match positions {
            Some(pos_list) if !pos_list.is_empty() => {
                for &p in pos_list {
                    for &(_, j_opt) in self.get(p) {
                        if let Some(j) = j_opt {
                            image.insert(j);
                        }
                    }
                }
            }
            _ => {
                for &(_, j_opt) in &self.pairs {
                    if let Some(j) = j_opt {
                        image.insert(j);
                    }
                }
            }
        }
        image.into_iter().collect()
    }

    /// Return `true` if every pair in `self` is contained in `other`.
    #[must_use]
    pub fn is_subset(&self, other: &Self) -> bool {
        self.pairs.is_subset(&other.pairs)
    }

    /// Return the intersection of `self` and `other`.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        Self::new(self.pairs.intersection(&other.pairs).copied())
    }

    /// Format in Python NLTK `repr(Alignment)` style (`"Alignment([(0, None), (0, 1)])"`).
    #[must_use]
    pub fn format_repr(&self) -> String {
        let items: Vec<String> = self
            .pairs
            .iter()
            .map(|&(i, j_opt)| match j_opt {
                Some(j) => format!("({i}, {j})"),
                None => format!("({i}, None)"),
            })
            .collect();
        format!("Alignment([{}])", items.join(", "))
    }
}

impl fmt::Display for Alignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for &(i, j_opt) in &self.pairs {
            if let Some(j) = j_opt {
                if !first {
                    f.write_str(" ")?;
                }
                write!(f, "{i}-{j}")?;
                first = false;
            }
        }
        Ok(())
    }
}

fn dot_escape(text: &str) -> Result<String> {
    if text.contains('\0') {
        return Err(NltkError::invalid_argument(
            "text",
            "AlignedSent labels cannot contain NUL bytes",
        ));
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    Ok(out)
}

fn sanitize_preview(words: &[String]) -> String {
    let joined = words.join(" ");
    let prefix: String = joined.chars().take(20).collect();
    let mut out = String::with_capacity(prefix.len());
    for ch in prefix.chars() {
        if ch.is_control() {
            for esc in ch.escape_default() {
                out.push(esc);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn validate_alignment_bounds(
    num_words: usize,
    num_mots: usize,
    alignment: &Alignment,
) -> Result<()> {
    for &(i, j_opt) in alignment.pairs() {
        if i >= num_words {
            return Err(NltkError::invalid_argument(
                "alignment",
                format!("alignment left index {i} is outside boundary of words (len {num_words})"),
            ));
        }
        if let Some(j) = j_opt
            && j >= num_mots
        {
            return Err(NltkError::invalid_argument(
                "alignment",
                format!("alignment right index {j} is outside boundary of mots (len {num_mots})"),
            ));
        }
    }
    Ok(())
}

// DD:DQ-115 — Encapsulate target words, source mots, and validated Alignment without Graphviz subprocess execution.
/// A parallel sentence pair (`words` = target, `mots` = source) paired with a validated [`Alignment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedSent {
    words: Vec<String>,
    mots: Vec<String>,
    alignment: Alignment,
}

impl AlignedSent {
    /// Construct a validated [`AlignedSent`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(
        words: Vec<String>,
        mots: Vec<String>,
        alignment: Option<Alignment>,
    ) -> Result<Self> {
        let align = alignment.unwrap_or_default();
        validate_alignment_bounds(words.len(), mots.len(), &align)?;
        Ok(Self {
            words,
            mots,
            alignment: align,
        })
    }

    /// Convenience constructor from string slices with an empty alignment.
    #[must_use]
    pub fn from_slices(words: &[&str], mots: &[&str]) -> Self {
        Self {
            words: words.iter().map(|&s| s.to_owned()).collect(),
            mots: mots.iter().map(|&s| s.to_owned()).collect(),
            alignment: Alignment::default(),
        }
    }

    /// Return the target language words.
    #[must_use]
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// Return the source language words (`mots`).
    #[must_use]
    pub fn mots(&self) -> &[String] {
        &self.mots
    }

    /// Return the word-level alignment.
    #[must_use]
    pub fn alignment(&self) -> &Alignment {
        &self.alignment
    }

    /// Replace the alignment after verifying all indices lie within sentence bounds.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn set_alignment(&mut self, alignment: Alignment) -> Result<()> {
        validate_alignment_bounds(self.words.len(), self.mots.len(), &alignment)?;
        self.alignment = alignment;
        Ok(())
    }

    /// Return the inverted sentence pair (`mots` <-> `words`) with inverted alignment.
    #[must_use]
    pub fn invert(&self) -> Self {
        Self {
            words: self.mots.clone(),
            mots: self.words.clone(),
            alignment: self.alignment.invert(),
        }
    }

    /// Render a Graphviz DOT string with CWE-116 escaping and NUL rejection (no external `dot` subprocess).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn to_dot(&self) -> Result<String> {
        let escaped_words: Vec<String> = self
            .words
            .iter()
            .map(|w| dot_escape(w))
            .collect::<Result<_>>()?;
        let escaped_mots: Vec<String> = self
            .mots
            .iter()
            .map(|m| dot_escape(m))
            .collect::<Result<_>>()?;

        let mut s = String::from("graph align {\nnode[shape=plaintext]\n");
        for w in &escaped_words {
            s.push_str(&format!("\"{w}_source\" [label=\"{w}\"] \n"));
        }
        for m in &escaped_mots {
            s.push_str(&format!("\"{m}_target\" [label=\"{m}\"] \n"));
        }
        for &(i, j_opt) in self.alignment.pairs() {
            if let Some(j) = j_opt {
                s.push_str(&format!(
                    "\"{}_source\" -- \"{}_target\" \n",
                    escaped_words[i], escaped_mots[j]
                ));
            }
        }
        for i in 0..escaped_words.len().saturating_sub(1) {
            s.push_str(&format!(
                "\"{}_source\" -- \"{}_source\" [style=invis]\n",
                escaped_words[i],
                escaped_words[i + 1]
            ));
        }
        for i in 0..escaped_mots.len().saturating_sub(1) {
            s.push_str(&format!(
                "\"{}_target\" -- \"{}_target\" [style=invis]\n",
                escaped_mots[i],
                escaped_mots[i + 1]
            ));
        }
        let src_rank: Vec<String> = escaped_words
            .iter()
            .map(|w| format!("\"{w}_source\""))
            .collect();
        let trg_rank: Vec<String> = escaped_mots
            .iter()
            .map(|m| format!("\"{m}_target\""))
            .collect();
        s.push_str(&format!("{{rank = same; {}}}\n", src_rank.join(" ")));
        s.push_str(&format!("{{rank = same; {}}}\n", trg_rank.join(" ")));
        s.push('}');
        Ok(s)
    }
}

impl fmt::Display for AlignedSent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<AlignedSent: '{}...' -> '{}...'>",
            sanitize_preview(&self.words),
            sanitize_preview(&self.mots)
        )
    }
}

// DD:DQ-115 — Define deterministic PhraseTableEntry and PhraseTable ordered by descending log_prob.
/// Single translation option inside a [`PhraseTable`].
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseTableEntry {
    /// Target language phrase tokens.
    pub trg_phrase: Vec<String>,
    /// Log probability of translating the source phrase into `trg_phrase`.
    pub log_prob: f64,
}

/// Deterministic in-memory phrase translation table mapping source phrases to ranked target options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhraseTable {
    src_phrases: BTreeMap<Vec<String>, Vec<PhraseTableEntry>>,
}

impl PhraseTable {
    /// Create an empty [`PhraseTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a translation option `(trg_phrase, log_prob)` for `src_phrase`.
    ///
    /// Options for the same source phrase are kept sorted by descending `log_prob` with
    /// ascending lexicographic `trg_phrase` tie-breaking.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn add(
        &mut self,
        src_phrase: Vec<String>,
        trg_phrase: Vec<String>,
        log_prob: f64,
    ) -> Result<()> {
        if !log_prob.is_finite() {
            return Err(NltkError::invalid_argument(
                "log_prob",
                format!("phrase log probability must be finite, got {log_prob}"),
            ));
        }
        let entries = self.src_phrases.entry(src_phrase).or_default();
        entries.push(PhraseTableEntry {
            trg_phrase,
            log_prob,
        });
        entries.sort_by(|a, b| {
            b.log_prob
                .total_cmp(&a.log_prob)
                .then_with(|| a.trg_phrase.cmp(&b.trg_phrase))
        });
        Ok(())
    }

    /// Return `true` if `src_phrase` has at least one registered translation option.
    #[must_use]
    pub fn contains(&self, src_phrase: &[String]) -> bool {
        self.src_phrases.contains_key(src_phrase)
    }

    /// Return the ranked translation options for `src_phrase`, if present.
    #[must_use]
    pub fn translations_for(&self, src_phrase: &[String]) -> Option<&[PhraseTableEntry]> {
        self.src_phrases.get(src_phrase).map(Vec::as_slice)
    }

    /// Return the number of distinct source phrases in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.src_phrases.len()
    }

    /// Return `true` when the phrase table contains no source phrases.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.src_phrases.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_sparse_giza_null_and_inversion() {
        let a = Alignment::from_string("0-0 2-1 9-2 21-3 10-4 7-5").unwrap();
        assert_eq!(a.get(2), &[(2, Some(1))]);
        assert_eq!(a.get(3), &[]);
        assert_eq!(a.range(Some(&[2, 9])), vec![1, 2]);
        assert_eq!(a.invert().to_string(), "0-0 1-2 2-9 3-21 4-10 5-7");

        // Huge index stays sparse (CVE-2026-12837).
        let huge = Alignment::from_string("0-0 999999999-1").unwrap();
        assert_eq!(huge.get(999_999_999), &[(999_999_999, Some(1))]);
        assert_eq!(huge.get(1), &[]);

        // NULL targets sort first in repr and are omitted in Display/invert.
        let with_null = Alignment::new([(0, Some(2)), (0, None), (0, Some(1)), (1, Some(0))]);
        assert_eq!(
            with_null.format_repr(),
            "Alignment([(0, None), (0, 1), (0, 2), (1, 0)])"
        );
        assert_eq!(with_null.to_string(), "0-1 0-2 1-0");
        assert_eq!(with_null.invert().to_string(), "0-1 1-0 2-0");

        // Malformed GIZA strings rejected.
        for bad in ["x-0", "0-x", "0", "0-0-0", "-1-0", "0-0\x001-1"] {
            assert!(Alignment::from_string(bad).is_err(), "should fail: {bad}");
        }
    }

    #[test]
    fn aligned_sent_bounds_and_dot_cwe116_escaping() {
        let bad = AlignedSent::new(
            vec!["a".into()],
            vec!["b".into()],
            Some(Alignment::from_string("3-0").unwrap()),
        );
        assert!(bad.is_err());

        let hostile = AlignedSent::new(
            vec!["x\"] ; evil [label=\"".into(), "ok".into()],
            vec!["y".into()],
            Some(Alignment::from_string("0-0").unwrap()),
        )
        .unwrap();
        let dot = hostile.to_dot().unwrap();
        assert!(dot.contains("x\\\"] ; evil [label=\\\""));

        let nul_sent = AlignedSent::new(
            vec!["a\0b".into()],
            vec!["y".into()],
            Some(Alignment::from_string("0-0").unwrap()),
        )
        .unwrap();
        assert!(nul_sent.to_dot().is_err());
    }
}
