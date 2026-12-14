//! SentiWordNet 3.0 sentiment lexicon reader (`SentiWordNetCorpusReader`, `SentiSynset`).

use std::collections::BTreeMap;
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::wordnet::{Synset, SynsetId, WordNetCorpusReader, WordNetPos};

/// Floating-point tolerance when verifying `pos_score + neg_score <= 1.0`.
const SCORE_SUM_TOLERANCE: f64 = 1.0e-6;

// DD:DQ-88 — Represent SentiWordNet sentiment scores with validated [0.0, 1.0] invariants and optional Synset linkage.
/// Sentiment polarity entry for a single WordNet synset.
#[derive(Debug, Clone, PartialEq)]
pub struct SentiSynset {
    synset_id: SynsetId,
    pos_score: f64,
    neg_score: f64,
    obj_score: f64,
    synset: Option<Synset>,
}

impl SentiSynset {
    /// Return the synset identifier (`(pos, offset)`).
    pub fn synset_id(&self) -> SynsetId {
        self.synset_id
    }

    /// Return the linked [`Synset`] when a [`WordNetCorpusReader`] was attached.
    pub fn synset(&self) -> Option<&Synset> {
        self.synset.as_ref()
    }

    /// Return the canonical synset name when linked to WordNet, or `"<offset>-<pos>"` otherwise.
    pub fn name(&self) -> String {
        match &self.synset {
            Some(ss) => ss.name().to_owned(),
            None => self.synset_id.to_string(),
        }
    }

    /// Return the positivity score in `[0.0, 1.0]`.
    pub fn pos_score(&self) -> f64 {
        self.pos_score
    }

    /// Return the negativity score in `[0.0, 1.0]`.
    pub fn neg_score(&self) -> f64 {
        self.neg_score
    }

    /// Return the objectivity score (`1.0 - (pos_score + neg_score)`).
    pub fn obj_score(&self) -> f64 {
        self.obj_score
    }
}

impl fmt::Display for SentiSynset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<{}: PosScore={} NegScore={}>",
            self.name(),
            self.pos_score,
            self.neg_score
        )
    }
}

// DD:DQ-88 — Support standalone (pos, offset) SentiWordNet queries and optional WordNet-linked queries.
// DD:F-3 — Reject non-finite or out-of-range SentiWordNet scores with NltkError::Domain.
/// Thread-safe, stateless-global-free reader for SentiWordNet (`SentiWordNet_3.0.0.txt`).
#[derive(Debug, Clone)]
pub struct SentiWordNetCorpusReader {
    base: CorpusBase,
    db: BTreeMap<(WordNetPos, u32), (f64, f64)>,
    wordnet: Option<WordNetCorpusReader>,
}

impl SentiWordNetCorpusReader {
    /// Construct a standalone [`SentiWordNetCorpusReader`] with default UTF-8 encoding and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, CorpusEncoding::Utf8, CorpusLimits::default())
    }

    /// Construct a [`SentiWordNetCorpusReader`] with explicit encoding and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        encoding: CorpusEncoding,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        let files = base.fileids();
        if files.len() != 1 {
            return Err(NltkError::invalid_argument(
                "fileids",
                format!(
                    "SentiWordNet requires exactly one data file, found {}",
                    files.len()
                ),
            ));
        }
        let text = base.read_file_text(&files[0])?;
        let db = parse_sentiwordnet_table(&text)?;
        Ok(Self {
            base,
            db,
            wordnet: None,
        })
    }

    /// Attach a [`WordNetCorpusReader`] to enable synset-name and lemma-based lookups.
    pub fn with_wordnet(mut self, wordnet: WordNetCorpusReader) -> Self {
        self.wordnet = Some(wordnet);
        self
    }

    /// Return the number of indexed sentiment entries.
    pub fn len(&self) -> usize {
        self.db.len()
    }

    /// Return `true` if no sentiment entries are loaded.
    pub fn is_empty(&self) -> bool {
        self.db.is_empty()
    }

    /// Look up sentiment scores directly by `(pos, offset)` without requiring WordNet.
    ///
    /// Adjective satellites (`WordNetPos::AdjectiveSatellite`) are normalized to `WordNetPos::Adjective`
    /// matching SentiWordNet 3.0 indexing.
    pub fn senti_synset_by_pos_and_offset(
        &self,
        pos: WordNetPos,
        offset: u32,
    ) -> Option<SentiSynset> {
        let norm_pos = normalize_swn_pos(pos);
        let &(pos_score, neg_score) = self.db.get(&(norm_pos, offset))?;
        let linked = self
            .wordnet
            .as_ref()
            .and_then(|wn| wn.synset_from_pos_and_offset(pos, offset));
        let actual_id = linked
            .as_ref()
            .map(Synset::id)
            .unwrap_or(SynsetId { pos, offset });
        Some(build_senti_synset(actual_id, pos_score, neg_score, linked))
    }

    /// Look up a [`SentiSynset`] by WordNet synset name (for example `"breakdown.n.03"`).
    ///
    /// Requires a [`WordNetCorpusReader`] attached via [`Self::with_wordnet`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn senti_synset(&self, synset_name: &str) -> Result<Option<SentiSynset>> {
        let wn = self.require_wordnet()?;
        let synset = wn.synset(synset_name)?;
        let norm_pos = normalize_swn_pos(synset.pos());
        let Some(&(pos_score, neg_score)) = self.db.get(&(norm_pos, synset.offset())) else {
            return Ok(None);
        };
        Ok(Some(build_senti_synset(
            synset.id(),
            pos_score,
            neg_score,
            Some(synset),
        )))
    }

    /// Look up all [`SentiSynset`] entries for a word and optional part of speech.
    ///
    /// Requires a [`WordNetCorpusReader`] attached via [`Self::with_wordnet`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn senti_synsets(&self, word: &str, pos: Option<WordNetPos>) -> Result<Vec<SentiSynset>> {
        let wn = self.require_wordnet()?;
        let synsets = wn.synsets(word, pos)?;
        let mut out = Vec::new();
        for ss in synsets {
            let norm_pos = normalize_swn_pos(ss.pos());
            if let Some(&(pos_score, neg_score)) = self.db.get(&(norm_pos, ss.offset())) {
                out.push(build_senti_synset(ss.id(), pos_score, neg_score, Some(ss)));
            }
        }
        Ok(out)
    }

    /// Return all indexed [`SentiSynset`] entries in deterministic `(pos, offset)` order.
    pub fn all_senti_synsets(&self) -> Vec<SentiSynset> {
        self.db
            .iter()
            .map(|(&(pos, offset), &(pos_score, neg_score))| {
                let linked = self
                    .wordnet
                    .as_ref()
                    .and_then(|wn| wn.synset_from_pos_and_offset(pos, offset));
                let id = linked
                    .as_ref()
                    .map(Synset::id)
                    .unwrap_or(SynsetId { pos, offset });
                build_senti_synset(id, pos_score, neg_score, linked)
            })
            .collect()
    }

    fn require_wordnet(&self) -> Result<&WordNetCorpusReader> {
        self.wordnet.as_ref().ok_or_else(|| {
            NltkError::domain(
                "corpus",
                "SentiWordNet name/word queries require attaching a WordNetCorpusReader via with_wordnet()",
            )
        })
    }
}

impl CorpusReader for SentiWordNetCorpusReader {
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

fn normalize_swn_pos(pos: WordNetPos) -> WordNetPos {
    if pos == WordNetPos::AdjectiveSatellite {
        WordNetPos::Adjective
    } else {
        pos
    }
}

fn build_senti_synset(
    synset_id: SynsetId,
    pos_score: f64,
    neg_score: f64,
    synset: Option<Synset>,
) -> SentiSynset {
    let obj_score = (1.0 - (pos_score + neg_score)).max(0.0);
    SentiSynset {
        synset_id,
        pos_score,
        neg_score,
        obj_score,
        synset,
    }
}

fn parse_sentiwordnet_table(text: &str) -> Result<BTreeMap<(WordNetPos, u32), (f64, f64)>> {
    let mut db = BTreeMap::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').map(str::trim).collect();
        if fields.len() != 6 {
            return Err(NltkError::domain(
                "corpus",
                format!(
                    "SentiWordNet line {} has {} tab fields, expected 6",
                    idx + 1,
                    fields.len()
                ),
            ));
        }
        if fields[0].is_empty() && fields[1].is_empty() {
            // Trailing blank-tab footer line present in SentiWordNet_3.0.0.txt.
            continue;
        }
        let pos = WordNetPos::from_code(fields[0]).map_err(|_| {
            NltkError::domain(
                "corpus",
                format!(
                    "SentiWordNet line {} has invalid POS `{}`",
                    idx + 1,
                    fields[0]
                ),
            )
        })?;
        let norm_pos = normalize_swn_pos(pos);
        let offset = fields[1].parse::<u32>().map_err(|_| {
            NltkError::domain(
                "corpus",
                format!(
                    "SentiWordNet line {} has invalid offset `{}`",
                    idx + 1,
                    fields[1]
                ),
            )
        })?;
        let pos_score = parse_score(fields[2], "pos_score", idx + 1)?;
        let neg_score = parse_score(fields[3], "neg_score", idx + 1)?;
        if pos_score + neg_score > 1.0 + SCORE_SUM_TOLERANCE {
            return Err(NltkError::domain(
                "corpus",
                format!(
                    "SentiWordNet line {} has pos_score + neg_score = {} > 1.0",
                    idx + 1,
                    pos_score + neg_score
                ),
            ));
        }
        db.insert((norm_pos, offset), (pos_score, neg_score));
    }
    Ok(db)
}

fn parse_score(raw: &str, field: &str, line_num: usize) -> Result<f64> {
    let val = raw.parse::<f64>().map_err(|_| {
        NltkError::domain(
            "corpus",
            format!("SentiWordNet line {line_num} has invalid `{field}` value `{raw}`"),
        )
    })?;
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(NltkError::domain(
            "corpus",
            format!("SentiWordNet line {line_num} has out-of-range `{field}` value `{val}`"),
        ));
    }
    Ok(val)
}
