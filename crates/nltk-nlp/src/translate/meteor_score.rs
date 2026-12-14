//! METEOR (Metric for Evaluation of Translation with Explicit ORdering) evaluation metric
//! (Lavie & Agarwal, 2007).
//!
//! Replaces Python NLTK's global `wordnet` default with explicit [`MeteorOptions`] injection
//! and enforces linear-time reverse reference indexing (CVE-2026-12929).

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_corpus::reader::wordnet::WordNetCorpusReader;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::stem::{PorterStemmer, StemmerI};

/// Default precision/recall balance `alpha` (`0.9`).
pub const DEFAULT_METEOR_ALPHA: f64 = 0.9;

/// Default fragmentation exponent `beta` (`3.0`).
pub const DEFAULT_METEOR_BETA: f64 = 3.0;

/// Default fragmentation penalty weight `gamma` (`0.5`).
pub const DEFAULT_METEOR_GAMMA: f64 = 0.5;

// DD:F-2 — Use Default + builder options struct for stateless METEOR configuration.
// DD:DQ-116 — Inject optional StemmerI and WordNetCorpusReader via MeteorOptions without global WordNet loading.
/// Stateless options controlling [`single_meteor_score`] and [`meteor_score`].
///
/// When `wordnet` is `None`, alignment performs the 2-stage `exact -> stem` matching pipeline.
/// When `wordnet` is `Some(reader)`, alignment performs the full 3-stage `exact -> stem -> wordnet`
/// synonym matching pipeline.
pub struct MeteorOptions<'a> {
    /// Optional custom stemmer (defaults to [`PorterStemmer::new()`] when `None`).
    pub stemmer: Option<&'a dyn StemmerI>,
    /// Optional [`WordNetCorpusReader`] enabling stage-3 synonym matching.
    pub wordnet: Option<&'a WordNetCorpusReader>,
    /// Relative balance between precision and recall (default `0.9`).
    pub alpha: f64,
    /// Fragmentation penalty exponent (default `3.0`).
    pub beta: f64,
    /// Fragmentation penalty weight (default `0.5`).
    pub gamma: f64,
    /// Lowercase input tokens before alignment (default `true`, matching Python `str.lower`).
    pub lowercase: bool,
}

impl Default for MeteorOptions<'_> {
    fn default() -> Self {
        Self {
            stemmer: None,
            wordnet: None,
            alpha: DEFAULT_METEOR_ALPHA,
            beta: DEFAULT_METEOR_BETA,
            gamma: DEFAULT_METEOR_GAMMA,
            lowercase: true,
        }
    }
}

impl<'a> MeteorOptions<'a> {
    /// Create default [`MeteorOptions`] (exact + Porter stemmer, no WordNet).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a custom [`StemmerI`].
    #[must_use]
    pub fn with_stemmer(mut self, stemmer: &'a dyn StemmerI) -> Self {
        self.stemmer = Some(stemmer);
        self
    }

    /// Attach an explicit [`WordNetCorpusReader`] to enable stage-3 synonym matching.
    #[must_use]
    pub fn with_wordnet(mut self, wordnet: &'a WordNetCorpusReader) -> Self {
        self.wordnet = Some(wordnet);
        self
    }

    /// Override `alpha`.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Override `beta`.
    #[must_use]
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// Override `gamma`.
    #[must_use]
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Toggle lowercasing preprocessing.
    #[must_use]
    pub fn with_lowercase(mut self, lowercase: bool) -> Self {
        self.lowercase = lowercase;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha > 1.0 {
            return Err(NltkError::invalid_argument(
                "alpha",
                "METEOR alpha must be finite and within [0.0, 1.0]",
            ));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(NltkError::invalid_argument(
                "beta",
                "METEOR beta must be finite and non-negative",
            ));
        }
        if !self.gamma.is_finite() || self.gamma < 0.0 || self.gamma > 1.0 {
            return Err(NltkError::invalid_argument(
                "gamma",
                "METEOR gamma must be finite and within [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Output of METEOR alignment stages: `(matched_pairs, unmatched_hyp, unmatched_ref)`.
pub type MeteorAlignResult = (
    Vec<(usize, usize)>,
    Vec<(usize, String)>,
    Vec<(usize, String)>,
);

type EnumTokens = Vec<(usize, String)>;

fn generate_enums(
    hypothesis: &[&str],
    reference: &[&str],
    lowercase: bool,
) -> (EnumTokens, EnumTokens) {
    let prep = |w: &str| {
        if lowercase {
            w.to_lowercase()
        } else {
            w.to_owned()
        }
    };
    let h = hypothesis
        .iter()
        .enumerate()
        .map(|(i, &w)| (i, prep(w)))
        .collect();
    let r = reference
        .iter()
        .enumerate()
        .map(|(i, &w)| (i, prep(w)))
        .collect();
    (h, r)
}

fn match_enums(enum_hyp: &[(usize, String)], enum_ref: &[(usize, String)]) -> MeteorAlignResult {
    // Linear-time reverse reference index preventing quadratic CWE-770 / CVE-2026-12929 DoS.
    let mut ref_positions: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (j, (_, ref_word)) in enum_ref.iter().enumerate() {
        ref_positions.entry(ref_word.as_str()).or_default().push(j);
    }

    let mut matched_hyp = BTreeSet::new();
    let mut matched_ref = BTreeSet::new();
    let mut word_match = Vec::new();

    for i in (0..enum_hyp.len()).rev() {
        if let Some(positions) = ref_positions.get_mut(enum_hyp[i].1.as_str())
            && let Some(j) = positions.pop()
        {
            matched_hyp.insert(i);
            matched_ref.insert(j);
            word_match.push((enum_hyp[i].0, enum_ref[j].0));
        }
    }

    let rem_hyp = enum_hyp
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if matched_hyp.contains(&i) {
                None
            } else {
                Some(p.clone())
            }
        })
        .collect();
    let rem_ref = enum_ref
        .iter()
        .enumerate()
        .filter_map(|(j, p)| {
            if matched_ref.contains(&j) {
                None
            } else {
                Some(p.clone())
            }
        })
        .collect();
    (word_match, rem_hyp, rem_ref)
}

/// Stage 1: Exact token matching between `hypothesis` and `reference`.
#[must_use]
pub fn exact_match(hypothesis: &[&str], reference: &[&str]) -> MeteorAlignResult {
    let (h, r) = generate_enums(hypothesis, reference, true);
    match_enums(&h, &r)
}

fn enum_stem_match(
    enum_hyp: &[(usize, String)],
    enum_ref: &[(usize, String)],
    stemmer: &dyn StemmerI,
) -> Result<MeteorAlignResult> {
    let stemmed_hyp: Vec<(usize, String)> = enum_hyp
        .iter()
        .map(|(idx, w)| Ok((*idx, stemmer.stem(w)?)))
        .collect::<Result<_>>()?;
    let stemmed_ref: Vec<(usize, String)> = enum_ref
        .iter()
        .map(|(idx, w)| Ok((*idx, stemmer.stem(w)?)))
        .collect::<Result<_>>()?;

    Ok(match_enums(&stemmed_hyp, &stemmed_ref))
}

/// Stage 2: Stemmed token matching using `stemmer`.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn stem_match(
    hypothesis: &[&str],
    reference: &[&str],
    stemmer: &dyn StemmerI,
) -> Result<MeteorAlignResult> {
    let (h, r) = generate_enums(hypothesis, reference, true);
    enum_stem_match(&h, &r, stemmer)
}

fn enum_wordnetsyn_match(
    enum_hyp: &[(usize, String)],
    enum_ref: &[(usize, String)],
    wn: &WordNetCorpusReader,
) -> Result<MeteorAlignResult> {
    let mut ref_positions: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (j, (_, ref_word)) in enum_ref.iter().enumerate() {
        ref_positions.entry(ref_word.as_str()).or_default().push(j);
    }

    let mut matched_hyp = BTreeSet::new();
    let mut matched_ref = BTreeSet::new();
    let mut word_match = Vec::new();

    for i in (0..enum_hyp.len()).rev() {
        let word = enum_hyp[i].1.as_str();
        let mut syns: BTreeSet<String> = BTreeSet::new();
        syns.insert(word.to_owned());
        for ss in wn.synsets(word, None)? {
            for lemma in ss.lemma_names() {
                if !lemma.contains('_') {
                    syns.insert(lemma);
                }
            }
        }

        let mut best_j: Option<usize> = None;
        let mut best_word: Option<String> = None;
        for syn in &syns {
            if let Some(positions) = ref_positions.get(syn.as_str())
                && let Some(&last_pos) = positions.last()
                && best_j.is_none_or(|bj| last_pos > bj)
            {
                best_j = Some(last_pos);
                best_word = Some(syn.clone());
            }
        }

        if let (Some(j), Some(w)) = (best_j, best_word) {
            if let Some(pos_list) = ref_positions.get_mut(w.as_str()) {
                pos_list.pop();
            }
            matched_hyp.insert(i);
            matched_ref.insert(j);
            word_match.push((enum_hyp[i].0, enum_ref[j].0));
        }
    }

    let rem_hyp = enum_hyp
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if matched_hyp.contains(&i) {
                None
            } else {
                Some(p.clone())
            }
        })
        .collect();
    let rem_ref = enum_ref
        .iter()
        .enumerate()
        .filter_map(|(j, p)| {
            if matched_ref.contains(&j) {
                None
            } else {
                Some(p.clone())
            }
        })
        .collect();
    Ok((word_match, rem_hyp, rem_ref))
}

/// Stage 3: WordNet synonym matching using an explicit [`WordNetCorpusReader`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn wordnetsyn_match(
    hypothesis: &[&str],
    reference: &[&str],
    wn: &WordNetCorpusReader,
) -> Result<MeteorAlignResult> {
    let (h, r) = generate_enums(hypothesis, reference, true);
    enum_wordnetsyn_match(&h, &r, wn)
}

/// Sequentially align `hypothesis` to `reference` through exact, stem, and (optional) WordNet stages.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn align_words(
    hypothesis: &[&str],
    reference: &[&str],
    options: &MeteorOptions<'_>,
) -> Result<MeteorAlignResult> {
    let (enum_hyp, enum_ref) = generate_enums(hypothesis, reference, options.lowercase);
    let (exact, rem_h, rem_r) = match_enums(&enum_hyp, &enum_ref);

    let default_stemmer = PorterStemmer::new();
    let stemmer: &dyn StemmerI = options.stemmer.unwrap_or(&default_stemmer);
    let (stemmed, rem_h, rem_r) = enum_stem_match(&rem_h, &rem_r, stemmer)?;

    let (wns, rem_h, rem_r) = match options.wordnet {
        Some(wn) => enum_wordnetsyn_match(&rem_h, &rem_r, wn)?,
        None => (Vec::new(), rem_h, rem_r),
    };

    let mut all = exact;
    all.extend(stemmed);
    all.extend(wns);
    all.sort_by_key(|&(h_idx, _)| h_idx);
    Ok((all, rem_h, rem_r))
}

fn count_chunks(matches: &[(usize, usize)]) -> usize {
    if matches.is_empty() {
        return 0;
    }
    let mut chunks = 1usize;
    for pair in matches.windows(2) {
        if !(pair[1].0 == pair[0].0 + 1 && pair[1].1 == pair[0].1 + 1) {
            chunks += 1;
        }
    }
    chunks
}

// DD:DQ-116 — Compute single-reference METEOR score with explicit stateless MeteorOptions.
/// Compute sentence-level METEOR score between a single `reference` and `hypothesis`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn single_meteor_score(
    reference: &[&str],
    hypothesis: &[&str],
    options: &MeteorOptions<'_>,
) -> Result<f64> {
    options.validate()?;
    let translation_len = hypothesis.len();
    let reference_len = reference.len();
    if translation_len == 0 || reference_len == 0 {
        return Ok(0.0);
    }

    let (matches, _, _) = align_words(hypothesis, reference, options)?;
    let matches_count = matches.len();
    if matches_count == 0 {
        return Ok(0.0);
    }

    let precision = (matches_count as f64) / (translation_len as f64);
    let recall = (matches_count as f64) / (reference_len as f64);
    let fmean_denom = options.alpha * precision + (1.0 - options.alpha) * recall;
    if fmean_denom == 0.0 {
        return Ok(0.0);
    }
    let fmean = (precision * recall) / fmean_denom;
    let chunk_count = count_chunks(&matches) as f64;
    let frag_frac = chunk_count / (matches_count as f64);
    let penalty = options.gamma * frag_frac.powf(options.beta);
    Ok((1.0 - penalty) * fmean)
}

/// Compute multi-reference METEOR score by taking the maximum [`single_meteor_score`] across `references`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn meteor_score(
    references: &[&[&str]],
    hypothesis: &[&str],
    options: &MeteorOptions<'_>,
) -> Result<f64> {
    options.validate()?;
    if references.is_empty() {
        return Err(NltkError::invalid_argument(
            "references",
            "at least one reference sentence is required for METEOR",
        ));
    }
    let mut best = f64::NEG_INFINITY;
    for &reference in references {
        let s = single_meteor_score(reference, hypothesis, options)?;
        if s > best {
            best = s;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use nltk_resf_corpus::loaders::wordnet_with_finder;
    use nltk_resf_infra::data::DataFinder;

    use super::*;

    #[test]
    fn meteor_offline_two_stage_and_cve_2026_12929_linear() {
        let opts = MeteorOptions::new();
        let ref_cat = ["The", "cat", "sat", "on", "the", "mat"];
        let hyp_same = ["The", "cat", "sat", "on", "the", "mat"];
        let hyp_perm = ["on", "the", "mat", "sat", "the", "cat"];
        let same = single_meteor_score(&ref_cat, &hyp_same, &opts).unwrap();
        assert!((same - 0.9977).abs() < 1e-2, "got {same}");
        let perm = single_meteor_score(&ref_cat, &hyp_perm, &opts).unwrap();
        assert!((perm - 0.5).abs() < 1e-12, "got {perm}");

        let zero = single_meteor_score(
            &["this", "is", "a", "cat"],
            &["non", "matching", "hypothesis"],
            &opts,
        )
        .unwrap();
        assert_eq!(zero, 0.0);

        // Large disjoint input stays linear (CVE-2026-12929).
        let big_ref: Vec<String> = (0..5_000).map(|i| format!("r{i}")).collect();
        let big_hyp: Vec<String> = (0..5_000).map(|i| format!("h{i}")).collect();
        let big_ref_s: Vec<&str> = big_ref.iter().map(String::as_str).collect();
        let big_hyp_s: Vec<&str> = big_hyp.iter().map(String::as_str).collect();
        assert_eq!(
            single_meteor_score(&big_ref_s, &big_hyp_s, &opts).unwrap(),
            0.0
        );
    }

    #[test]
    fn meteor_live_wordnet_golden_parity_when_archive_present() {
        // DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
        let finder = {
            let env_dirs: Vec<PathBuf> = std::env::var_os("NLTK_DATA")
                .map(|val| {
                    std::env::split_paths(&val)
                        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                        .collect()
                })
                .unwrap_or_default();
            if !env_dirs.is_empty() {
                DataFinder::new(env_dirs)
            } else {
                let packages = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../../nltk-original/nltk_data/packages");
                if !packages.is_dir() {
                    return;
                }
                DataFinder::new(vec![packages])
            }
        };
        if finder.find("corpora/wordnet/index.noun").is_err() {
            return;
        }
        let wn = wordnet_with_finder(&finder).unwrap();
        let opts = MeteorOptions::new().with_wordnet(&wn);
        let hyp1 = [
            "It", "is", "a", "guide", "to", "action", "which", "ensures", "that", "the",
            "military", "always", "obeys", "the", "commands", "of", "the", "party",
        ];
        let ref1 = [
            "It", "is", "a", "guide", "to", "action", "that", "ensures", "that", "the", "military",
            "will", "forever", "heed", "Party", "commands",
        ];
        let score = single_meteor_score(&ref1, &hyp1, &opts).unwrap();
        assert!((score - 0.6944).abs() < 1e-3, "got {score}");
    }
}
