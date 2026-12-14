//! CMU Pronouncing Dictionary corpus reader (`CMUDictCorpusReader`).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::util::CorpusView;

// DD:DQ-77 — Provide CMUDictCorpusReader with deterministic BTreeMap pronunciation lookup.
/// Reader for the Carnegie Mellon Pronouncing Dictionary (`cmudict`).
///
/// Each non-empty line has the form `<WORD> <COUNTER> <PHONEME_1> ...`; blank and
/// whitespace-only lines are skipped safely without aborting iteration.
#[derive(Debug, Clone)]
pub struct CMUDictCorpusReader {
    base: CorpusBase,
}

impl CMUDictCorpusReader {
    /// Construct a [`CMUDictCorpusReader`] with default UTF-8 encoding and limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            EncodingSpec::default(),
            CorpusLimits::default(),
        )
    }

    /// Construct a [`CMUDictCorpusReader`] with explicit encoding and resource limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        encoding: impl Into<EncodingSpec>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        Ok(Self { base })
    }

    /// Return all `(lowercase_word, phonemes)` entries across the corpus in file order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn entries(&self) -> Result<Vec<(String, Vec<String>)>> {
        let mut out = Vec::new();
        for fid in self.base.fileids() {
            let text = self.base.read_file_text(fid)?;
            for (line_idx, line) in text.lines().enumerate() {
                let mut pieces = line.split_whitespace();
                let Some(word) = pieces.next() else {
                    // Blank or whitespace-only line: skip cleanly (CWE-20 regression parity).
                    continue;
                };
                let Some(_counter) = pieces.next() else {
                    return Err(NltkError::domain(
                        "corpus",
                        format!(
                            "malformed cmudict entry at `{fid}` line {}: missing counter column",
                            line_idx + 1
                        ),
                    ));
                };
                let phones: Vec<String> = pieces.map(ToOwned::to_owned).collect();
                out.push((word.to_ascii_lowercase(), phones));
            }
        }
        Ok(out)
    }

    /// Return a [`CorpusView`] over [`Self::entries`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn entries_view(&self) -> Result<CorpusView<(String, Vec<String>)>> {
        Ok(CorpusView::from_vec(self.entries()?))
    }

    /// Return all lowercase word entries in corpus order (including duplicates for multi-pronunciation words).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn words(&self) -> Result<Vec<String>> {
        Ok(self.entries()?.into_iter().map(|(w, _)| w).collect())
    }

    // DD:F-3 — Return deterministic BTreeMap mapping lowercase words to lists of phoneme transcriptions.
    /// Return the pronunciation dictionary as a deterministic `BTreeMap<String, Vec<Vec<String>>>`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn dict(&self) -> Result<BTreeMap<String, Vec<Vec<String>>>> {
        let mut map: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
        for (word, phones) in self.entries()? {
            map.entry(word).or_default().push(phones);
        }
        Ok(map)
    }
}

impl CorpusReader for CMUDictCorpusReader {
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
