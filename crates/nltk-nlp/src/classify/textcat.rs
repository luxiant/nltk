//! Character trigram language identification (`TextCat`, Cavnar & Trenkle / An Crubadan).

use std::collections::BTreeMap;
use std::fs;

use nltk_resf_core::probability::FreqDist;
use nltk_resf_infra::collections::OrderedMap;
use nltk_resf_infra::data::{ArchiveLimits, DataFinder, PathPointer};
use nltk_resf_infra::pathsec::SafeRoot;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};
use nltk_resf_text::tokenize::{NLTKWordTokenizer, TokenizerI};

// DD:DQ-95 — Define overflow-safe out-of-place penalty constant matching upstream TextCat ranking.
/// Penalty added per missing character trigram in [`TextCat::lang_dists`].
pub const DEFAULT_TEXTCAT_OUT_OF_PLACE_PENALTY: u64 = 1_000_000_000;

const CRUBADAN_RESOURCE: &str = "corpora/crubadan";
const CRUBADAN_TABLE_FILE: &str = "table.txt";
const PUNCTUATION_EXCEPT_APOSTROPHE_PATTERN: &str = r"[^\P{P}']+";

// DD:F-1 — Preserve TextCat API while eliminating global corpus cache state.
// DD:DQ-95 — Implement 3-tier stateless TextCat (from_profiles, load(&DataFinder), from_env).
/// Character-trigram language identifier using Cavnar & Trenkle out-of-place ranking distance.
///
/// Supports explicit in-memory profiles ([`TextCat::from_profiles`]), explicit [`DataFinder`]
/// loading of `corpora/crubadan` ([`TextCat::load`]), and environment-backed convenience loading
/// ([`TextCat::from_env`]).
#[derive(Debug, Clone)]
pub struct TextCat {
    /// ISO 639-3 language code -> (trigram -> 0-based rank).
    profiles: BTreeMap<String, BTreeMap<String, usize>>,
    punct_regex: BoundedRegex,
    tokenizer: NLTKWordTokenizer,
    out_of_place_penalty: u64,
}

impl TextCat {
    /// Construct a [`TextCat`] classifier from explicit language trigram frequency distributions.
    ///
    /// Within each language profile, trigrams are ranked in deterministic descending frequency
    /// order (tie-broken lexicographically).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_profiles(profiles: BTreeMap<String, FreqDist<String>>) -> Result<Self> {
        if profiles.is_empty() {
            return Err(NltkError::invalid_argument(
                "profiles",
                "TextCat requires at least one language profile",
            ));
        }
        let mut ranked = BTreeMap::new();
        for (lang, fdist) in profiles {
            let order: Vec<String> = fdist
                .most_common(None)
                .into_iter()
                .map(|(tri, _)| tri.clone())
                .collect();
            ranked.insert(lang, order);
        }
        Self::from_ranked_profiles(ranked)
    }

    /// Construct a [`TextCat`] classifier from pre-ranked language trigram lists (index 0 = most frequent).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_ranked_profiles(profiles: BTreeMap<String, Vec<String>>) -> Result<Self> {
        if profiles.is_empty() {
            return Err(NltkError::invalid_argument(
                "profiles",
                "TextCat requires at least one language profile",
            ));
        }
        let punct_regex = BoundedRegex::new(
            PUNCTUATION_EXCEPT_APOSTROPHE_PATTERN,
            RedosLimits::default(),
        )?;
        let mut rank_maps = BTreeMap::new();
        for (lang, trigrams) in profiles {
            let mut ranks = BTreeMap::new();
            for (idx, tri) in trigrams.into_iter().enumerate() {
                ranks.entry(tri).or_insert(idx);
            }
            rank_maps.insert(lang, ranks);
        }
        Ok(Self {
            profiles: rank_maps,
            punct_regex,
            tokenizer: NLTKWordTokenizer::new(),
            out_of_place_penalty: DEFAULT_TEXTCAT_OUT_OF_PLACE_PENALTY,
        })
    }

    /// Load An Crubadan language profiles from `corpora/crubadan` via an explicit [`DataFinder`].
    ///
    /// Preserves upstream first-entry-wins precedence for duplicate ISO 639-3 rows in `table.txt`
    /// and validates every `crubadan_code` against path traversal and control characters prior to
    /// opening `<code>-3grams.txt` (GHSA-j5pw).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Io`], [`NltkError::Serialization`], or [`NltkError::Domain`] if input
    /// validation, security/resource limits, or processing constraints fail.
    pub fn load(finder: &DataFinder) -> Result<Self> {
        let dir_ptr = match finder.find(CRUBADAN_RESOURCE) {
            Ok(ptr) => ptr,
            Err(_) => finder.find("corpora/crubadan/")?,
        };
        let archive_limits = finder.archive_limits();
        let table_bytes = read_crubadan_member(&dir_ptr, CRUBADAN_TABLE_FILE, archive_limits)?;
        let table_text = std::str::from_utf8(&table_bytes).map_err(|err| {
            NltkError::serialization(
                "utf-8",
                format!("crubadan `{CRUBADAN_TABLE_FILE}` is not valid UTF-8: {err}"),
            )
        })?;

        let mut ranked_profiles: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (line_idx, raw_line) in table_text.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 2 {
                return Err(NltkError::domain(
                    "classify",
                    format!(
                        "crubadan table.txt line {} expected at least 2 tab-separated columns",
                        line_idx + 1
                    ),
                ));
            }
            let crubadan_code = cols[0];
            let iso_code = cols[1].to_owned();
            validate_crubadan_code(crubadan_code)?;

            // Upstream CrubadanCorpusReader.iso_to_crubadan returns the first matching row.
            if ranked_profiles.contains_key(&iso_code) {
                continue;
            }

            let ngram_file = format!("{crubadan_code}-3grams.txt");
            let ngram_bytes = read_crubadan_member(&dir_ptr, &ngram_file, archive_limits)?;
            let ngram_text = std::str::from_utf8(&ngram_bytes).map_err(|err| {
                NltkError::serialization(
                    "utf-8",
                    format!("crubadan `{ngram_file}` is not valid UTF-8: {err}"),
                )
            })?;
            let trigrams = parse_crubadan_3grams(ngram_text, &ngram_file)?;
            ranked_profiles.insert(iso_code, trigrams);
        }

        if ranked_profiles.is_empty() {
            return Err(NltkError::domain(
                "classify",
                "crubadan table.txt contained no language profiles",
            ));
        }

        Self::from_ranked_profiles(ranked_profiles)
    }

    /// Convenience loader resolving `corpora/crubadan` via [`DataFinder::from_env()`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Io`], [`NltkError::Serialization`], or [`NltkError::Domain`] if input
    /// validation, security/resource limits, or processing constraints fail.
    pub fn from_env() -> Result<Self> {
        let finder = DataFinder::from_env();
        Self::load(&finder)
    }

    /// Return all supported ISO 639-3 language codes in deterministic sorted order.
    pub fn langs(&self) -> Vec<&str> {
        self.profiles.keys().map(String::as_str).collect()
    }

    /// Remove all Unicode punctuation characters except apostrophes (`'`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn remove_punctuation(&self, text: &str) -> Result<String> {
        let parts = self.punct_regex.split(text)?;
        Ok(parts.concat())
    }

    /// Build a character trigram [`FreqDist`] for `text` after stripping punctuation and wrapping
    /// each token with `<` and `>`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn profile(&self, text: &str) -> Result<FreqDist<String>> {
        let ordered = self.profile_ordered(text)?;
        let mut fdist = FreqDist::new();
        for (tri, count) in ordered.into_iter() {
            fdist.increment_by(tri, count)?;
        }
        Ok(fdist)
    }

    fn profile_ordered(&self, text: &str) -> Result<OrderedMap<String, u64>> {
        let clean = self.remove_punctuation(text)?;
        let tokens = self.tokenizer.tokenize(&clean)?;
        let mut counts: OrderedMap<String, u64> = OrderedMap::new();
        for token in tokens {
            let mut chars: Vec<char> = Vec::with_capacity(token.chars().count() + 2);
            chars.push('<');
            chars.extend(token.chars());
            chars.push('>');
            for window in chars.windows(3) {
                let mut tri = String::with_capacity(6);
                tri.push(window[0]);
                tri.push(window[1]);
                tri.push(window[2]);
                let next = match counts.get(&tri) {
                    Some(&c) => c.saturating_add(1),
                    None => 1,
                };
                counts.insert(tri, next);
            }
        }
        Ok(counts)
    }

    /// Compute the Cavnar & Trenkle out-of-place rank distance between `text` and every loaded
    /// language profile in linear $O(m \cdot |\text{langs}|)$ time (CWE-407).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn lang_dists(&self, text: &str) -> Result<BTreeMap<String, u128>> {
        let ordered = self.profile_ordered(text)?;
        let text_ranks: Vec<(&str, usize)> = ordered
            .iter()
            .enumerate()
            .map(|(rank, (tri, _))| (tri.as_str(), rank))
            .collect();

        let penalty = u128::from(self.out_of_place_penalty);
        let mut distances = BTreeMap::new();
        for (lang, lang_ranks) in &self.profiles {
            let mut total: u128 = 0;
            for &(trigram, text_rank) in &text_ranks {
                if let Some(&lang_rank) = lang_ranks.get(trigram) {
                    total = total.saturating_add(lang_rank.abs_diff(text_rank) as u128);
                } else {
                    total = total.saturating_add(penalty);
                }
            }
            distances.insert(lang.clone(), total);
        }
        Ok(distances)
    }

    /// Identify the unique most likely ISO 639-3 language code for `text`.
    ///
    /// Returns `Ok(None)` when the text is uninformative (all languages tie) or when two or more
    /// languages tie for the minimum distance.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn guess_language(&self, text: &str) -> Result<Option<String>> {
        let candidates = self.guess_languages(text)?;
        if candidates.len() == 1 {
            Ok(candidates.into_iter().next())
        } else {
            Ok(None)
        }
    }

    /// Return all ISO 639-3 language codes sharing the minimal out-of-place distance for `text`.
    ///
    /// Returns an empty `Vec` when `text` is uninformative (every loaded language achieves the
    /// exact same distance).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn guess_languages(&self, text: &str) -> Result<Vec<String>> {
        let distances = self.lang_dists(text)?;
        let Some(&min_dist) = distances.values().min() else {
            return Ok(Vec::new());
        };
        let candidates: Vec<String> = distances
            .iter()
            .filter_map(|(lang, &dist)| {
                if dist == min_dist {
                    Some(lang.clone())
                } else {
                    None
                }
            })
            .collect();
        if candidates.len() == distances.len() {
            return Ok(Vec::new());
        }
        Ok(candidates)
    }
}

fn validate_crubadan_code(code: &str) -> Result<()> {
    if code.is_empty()
        || code == "."
        || code == ".."
        || code.contains("..")
        || code.contains('/')
        || code.contains('\\')
        || code.chars().any(char::is_control)
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("invalid crubadan language code `{code}`"),
        ));
    }
    Ok(())
}

fn read_crubadan_member(
    dir_ptr: &PathPointer,
    file_name: &str,
    archive_limits: &ArchiveLimits,
) -> Result<Vec<u8>> {
    match dir_ptr {
        PathPointer::FileSystem(fs_ptr) => {
            let root = SafeRoot::new(fs_ptr.path())?;
            let safe_file = root.resolve(file_name)?;
            let meta = fs::symlink_metadata(safe_file.as_path()).map_err(|err| {
                NltkError::io(format!("inspecting crubadan file `{file_name}`"), err)
            })?;
            if meta.file_type().is_symlink() {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::SymlinkEscape,
                    format!("refusing symbolic link crubadan file `{file_name}`"),
                ));
            }
            fs::read(safe_file.as_path())
                .map_err(|err| NltkError::io(format!("reading crubadan file `{file_name}`"), err))
        }
        PathPointer::Zip(zip_ptr) => {
            let child = zip_ptr.join(file_name)?;
            child.read_bytes(archive_limits)
        }
        _ => Err(NltkError::domain(
            "classify",
            "unsupported PathPointer variant for crubadan corpus",
        )),
    }
}

fn parse_crubadan_3grams(content: &str, file_name: &str) -> Result<Vec<String>> {
    let mut trigrams = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((freq_str, trigram)) = line.split_once(' ') else {
            return Err(NltkError::domain(
                "classify",
                format!(
                    "crubadan `{file_name}` line {} must contain `<freq> <trigram>`",
                    idx + 1
                ),
            ));
        };
        if freq_str.parse::<u64>().is_err() || trigram.is_empty() {
            return Err(NltkError::domain(
                "classify",
                format!(
                    "crubadan `{file_name}` line {} contains malformed frequency or trigram",
                    idx + 1
                ),
            ));
        }
        trigrams.push(trigram.to_owned());
    }
    Ok(trigrams)
}
