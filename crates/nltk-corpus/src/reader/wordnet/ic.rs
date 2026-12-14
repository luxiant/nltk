//! WordNet Information Content (`WordNetIc`) tables, [`WordNetICCorpusReader`], and corpus IC builder.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nltk_resf_infra::{NltkError, Result};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};

use super::{POS_LIST, SynsetId, WordNetCorpusReader, WordNetPos};

// DD:DQ-86 — Represent WordNet Information Content tables deterministically with BTreeMap.
/// Information Content frequency counts grouped by [`WordNetPos`] and synset offset (`0` = taxonomy root).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WordNetIc {
    counts: BTreeMap<WordNetPos, BTreeMap<u32, f64>>,
}

impl WordNetIc {
    /// Create an empty [`WordNetIc`] table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`WordNetIc`] table from pre-populated counts.
    pub fn from_map(counts: BTreeMap<WordNetPos, BTreeMap<u32, f64>>) -> Self {
        Self { counts }
    }

    /// Return the underlying map of `WordNetPos -> (offset -> count)`.
    pub fn as_map(&self) -> &BTreeMap<WordNetPos, BTreeMap<u32, f64>> {
        &self.counts
    }

    /// Return the offset-count table for a specific [`WordNetPos`].
    pub fn pos_counts(&self, pos: WordNetPos) -> Option<&BTreeMap<u32, f64>> {
        let normalized = if pos == WordNetPos::AdjectiveSatellite {
            WordNetPos::Adjective
        } else {
            pos
        };
        self.counts.get(&normalized)
    }

    /// Return the root total count (`offset == 0`) for `pos`, if present.
    pub fn root_count(&self, pos: WordNetPos) -> Option<f64> {
        self.pos_counts(pos).and_then(|m| m.get(&0).copied())
    }

    /// Return the count for `(pos, offset)`, defaulting to `0.0` when `pos` exists but `offset` is absent.
    pub fn count(&self, pos: WordNetPos, offset: u32) -> Option<f64> {
        self.pos_counts(pos)
            .map(|m| m.get(&offset).copied().unwrap_or(0.0))
    }

    /// Insert or overwrite a count for `(pos, offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn insert(&mut self, pos: WordNetPos, offset: u32, value: f64) -> Result<()> {
        if !value.is_finite() || value < 0.0 {
            return Err(NltkError::invalid_argument(
                "value",
                "information content count must be finite and non-negative",
            ));
        }
        let normalized = if pos == WordNetPos::AdjectiveSatellite {
            WordNetPos::Adjective
        } else {
            pos
        };
        self.counts
            .entry(normalized)
            .or_default()
            .insert(offset, value);
        Ok(())
    }
}

// DD:DQ-86 — Parse corpora/wordnet_ic `.dat` files into deterministic WordNetIc tables.
/// Corpus reader for `corpora/wordnet_ic` information content `.dat` files.
#[derive(Debug, Clone)]
pub struct WordNetICCorpusReader {
    base: CorpusBase,
}

impl WordNetICCorpusReader {
    /// Construct a [`WordNetICCorpusReader`] with default UTF-8 encoding and limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, CorpusLimits::default())
    }

    /// Construct a [`WordNetICCorpusReader`] with explicit [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, CorpusEncoding::Utf8.into(), limits)?;
        Ok(Self { base })
    }

    /// Parse an information content `.dat` file (such as `"ic-brown.dat"`) into a [`WordNetIc`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn ic(&self, fileid: &str) -> Result<WordNetIc> {
        let raw = self.base.read_file_text(fileid)?;
        parse_wordnet_ic_str(&raw)
    }
}

impl CorpusReader for WordNetICCorpusReader {
    fn root(&self) -> &CorpusRoot {
        self.base.root()
    }
    fn limits(&self) -> &CorpusLimits {
        self.base.limits()
    }
    fn fileids(&self) -> &[String] {
        self.base.fileids()
    }
    fn encoding(&self, fileid: &str) -> CorpusEncoding {
        self.base.encoding(fileid)
    }
    fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.base.resolve_fileids(fileids)
    }
    fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>> {
        self.base.raw_bytes(fileids)
    }
    fn raw(&self, fileids: Option<&[&str]>) -> Result<String> {
        self.base.raw(fileids)
    }
    fn readme(&self) -> Result<String> {
        self.base.readme()
    }
}

/// Parse the text of a WordNet Information Content `.dat` file.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn parse_wordnet_ic_str(text: &str) -> Result<WordNetIc> {
    let mut counts: BTreeMap<WordNetPos, BTreeMap<u32, f64>> = BTreeMap::new();
    counts.insert(WordNetPos::Noun, BTreeMap::new());
    counts.insert(WordNetPos::Verb, BTreeMap::new());

    for (line_idx, line) in text.lines().enumerate() {
        if line_idx == 0 {
            // Skip header line (e.g., `wnver::eOS9lXC6GvMWznF1wkZofDdtbBU`).
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.len() < 2 || fields.len() > 3 {
            return Err(NltkError::domain(
                "wordnet",
                format!("malformed wordnet_ic line {}: `{trimmed}`", line_idx + 1),
            ));
        }

        let id_field = fields[0];
        let Some(pos_char) = id_field.chars().last() else {
            return Err(NltkError::domain(
                "wordnet",
                format!("empty synset field at wordnet_ic line {}", line_idx + 1),
            ));
        };
        let pos = match pos_char {
            'n' => WordNetPos::Noun,
            'v' => WordNetPos::Verb,
            other => {
                return Err(NltkError::domain(
                    "wordnet",
                    format!(
                        "unidentified part of speech `{other}` in wordnet_ic line {}",
                        line_idx + 1
                    ),
                ));
            }
        };
        let offset_str = &id_field[..id_field.len() - pos_char.len_utf8()];
        let offset = offset_str.parse::<u32>().map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!(
                    "invalid synset offset `{offset_str}` in wordnet_ic line {}",
                    line_idx + 1
                ),
            )
        })?;
        let value = fields[1].parse::<f64>().map_err(|_| {
            NltkError::domain(
                "wordnet",
                format!(
                    "invalid IC count `{}` in wordnet_ic line {}",
                    fields[1],
                    line_idx + 1
                ),
            )
        })?;
        if !value.is_finite() || value < 0.0 {
            return Err(NltkError::domain(
                "wordnet",
                format!(
                    "non-finite or negative IC count in wordnet_ic line {}",
                    line_idx + 1
                ),
            ));
        }

        let pos_map = counts.entry(pos).or_default();
        if fields.len() == 3 && fields[2] == "ROOT" {
            let root_entry = pos_map.entry(0).or_insert(0.0);
            *root_entry += value;
        }
        if value != 0.0 {
            pos_map.insert(offset, value);
        }
    }

    Ok(WordNetIc::from_map(counts))
}

// DD:DQ-86 — Compute WordNetIc directly from a token stream with optional equal weighting and smoothing.
/// Build a [`WordNetIc`] table from a token stream using WordNet hypernym closure counts.
pub(crate) fn compute_ic_from_tokens<I, S>(
    reader: &WordNetCorpusReader,
    tokens: I,
    weight_senses_equally: bool,
    smoothing: f64,
) -> Result<WordNetIc>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    if !smoothing.is_finite() || smoothing < 0.0 {
        return Err(NltkError::invalid_argument(
            "smoothing",
            "WordNet IC smoothing value must be finite and non-negative",
        ));
    }

    let mut token_counts: BTreeMap<String, usize> = BTreeMap::new();
    for tok in tokens {
        *token_counts.entry(tok.as_ref().to_owned()).or_insert(0) += 1;
    }

    let mut ic: BTreeMap<WordNetPos, BTreeMap<u32, f64>> = BTreeMap::new();
    for pos in POS_LIST {
        ic.insert(pos, BTreeMap::new());
    }

    if smoothing > 0.0 {
        for pos in POS_LIST {
            if let Some(pos_map) = ic.get_mut(&pos) {
                pos_map.insert(0, smoothing);
            }
        }
        for ss in reader.all_synsets(None) {
            let pos = if ss.pos() == WordNetPos::AdjectiveSatellite {
                WordNetPos::Adjective
            } else {
                ss.pos()
            };
            if let Some(pos_map) = ic.get_mut(&pos) {
                pos_map.insert(ss.offset(), smoothing);
            }
        }
    }

    let store = reader.store_arc();
    for (word, cnt) in token_counts {
        let possible = reader.synsets(&word, None)?;
        if possible.is_empty() {
            continue;
        }
        let weight = if weight_senses_equally {
            cnt as f64
        } else {
            (cnt as f64) / (possible.len() as f64)
        };

        for ss in possible {
            let pos = if ss.pos() == WordNetPos::AdjectiveSatellite {
                WordNetPos::Adjective
            } else {
                ss.pos()
            };
            let pos_map = ic.entry(pos).or_default();

            // Traverse all reachable ancestors (including self) once via BFS with depth guard.
            let mut visited: BTreeSet<SynsetId> = BTreeSet::new();
            let mut queue: VecDeque<(SynsetId, usize)> = VecDeque::new();
            visited.insert(ss.id());
            queue.push_back((ss.id(), 0));

            while let Some((curr, depth)) = queue.pop_front() {
                if depth > store.limits.max_closure_depth {
                    return Err(NltkError::domain(
                        "wordnet",
                        format!(
                            "hypernym traversal in ic() exceeded max_closure_depth ({})",
                            store.limits.max_closure_depth
                        ),
                    ));
                }
                *pos_map.entry(curr.offset).or_insert(0.0) += weight;
                for parent in store.broader_ids(curr) {
                    if visited.insert(parent) {
                        queue.push_back((parent, depth + 1));
                    }
                }
            }
            *pos_map.entry(0).or_insert(0.0) += weight;
        }
    }

    Ok(WordNetIc::from_map(ic))
}
