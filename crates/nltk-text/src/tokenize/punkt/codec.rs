//! Non-pickle `punkt_tab` codec (`PunktDecoder`) and sandboxed `DataFinder` loader.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::data::{DataFinder, PathPointer};
use nltk_resf_infra::error::{NltkError, Result, SecurityErrorKind};
use nltk_resf_infra::tabdata::{
    decode_int_map, decode_string_set, decode_table, encode_int_map, encode_string_set,
    encode_table,
};

use super::{PunktParameters, validate_punkt_language};

const FILE_ABBREV_TYPES: &str = "abbrev_types.txt";
const FILE_SENT_STARTERS: &str = "sent_starters.txt";
const FILE_COLLOCATIONS: &str = "collocations.tab";
const FILE_ORTHO_CONTEXT: &str = "ortho_context.tab";

// DD:DQ-56 — Represent the four UTF-8 files that constitute a punkt_tab language model.
/// In-memory representation of the four files making up a `punkt_tab` language directory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PunktTabFiles {
    /// Contents of `abbrev_types.txt` (one lowercase abbreviation type per line).
    pub abbrev_types: String,
    /// Contents of `sent_starters.txt` (one sentence starter type per line).
    pub sent_starters: String,
    /// Contents of `collocations.tab` (two tab-separated columns per line).
    pub collocations: String,
    /// Contents of `ortho_context.tab` (two tab-separated columns: word and integer flag mask).
    pub ortho_context: String,
}

impl PunktTabFiles {
    /// Decode four raw byte slices as strict UTF-8 into [`PunktTabFiles`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] when malformed encoded or textual formats occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_utf8_bytes(
        abbrev_types: &[u8],
        sent_starters: &[u8],
        collocations: &[u8],
        ortho_context: &[u8],
    ) -> Result<Self> {
        Ok(Self {
            abbrev_types: decode_strict_utf8(abbrev_types, FILE_ABBREV_TYPES)?,
            sent_starters: decode_strict_utf8(sent_starters, FILE_SENT_STARTERS)?,
            collocations: decode_strict_utf8(collocations, FILE_COLLOCATIONS)?,
            ortho_context: decode_strict_utf8(ortho_context, FILE_ORTHO_CONTEXT)?,
        })
    }
}

fn decode_strict_utf8(bytes: &[u8], file_name: &str) -> Result<String> {
    std::str::from_utf8(bytes)
        .map(ToOwned::to_owned)
        .map_err(|err| {
            NltkError::serialization(
                "utf-8",
                format!("punkt_tab file `{file_name}` is not valid UTF-8: {err}"),
            )
        })
}

// DD:DQ-18 — Consume layer-0 nltk_infra::tabdata codecs for domain Punkt tables.
// DD:DQ-26 — Reclaim PunktDecoder in layer-2 nltk-text::tokenize::punkt.
// DD:DQ-56 — Decode and encode non-pickle punkt_tab models with deterministic BTree ordering.
// DD:rej:pickle-deserialization — Support only text/TSV punkt_tab models, never Python pickle.
/// Non-pickle encoder and decoder for `punkt_tab` parameter bundles.
#[derive(Debug, Clone, Copy, Default)]
pub struct PunktDecoder;

impl PunktDecoder {
    /// Create a [`PunktDecoder`].
    pub fn new() -> Self {
        Self
    }

    /// Decode a four-file [`PunktTabFiles`] bundle into [`PunktParameters`].
    ///
    /// Empty files (such as `russian/collocations.tab` or `russian/sent_starters.txt`) are
    /// accepted as empty collections, while malformed column counts or non-integer masks are
    /// rejected with [`NltkError::Domain`] or [`NltkError::Serialization`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn decode(&self, files: &PunktTabFiles) -> Result<PunktParameters> {
        let abbrev_types = decode_string_set(&files.abbrev_types)?;
        let sent_starters = decode_string_set(&files.sent_starters)?;

        let colloc_rows = decode_table(&files.collocations)?;
        let mut collocations = BTreeSet::new();
        for (idx, row) in colloc_rows.into_iter().enumerate() {
            if row.len() != 2 {
                return Err(NltkError::domain(
                    "tokenize",
                    format!(
                        "punkt_tab `{FILE_COLLOCATIONS}` row {} must have exactly 2 columns, found {}",
                        idx + 1,
                        row.len()
                    ),
                ));
            }
            let mut iter = row.into_iter();
            // INVARIANT: `row.len() == 2` was checked immediately above.
            let first = iter.next().expect("two-column collocation row has first");
            // INVARIANT: `row.len() == 2` was checked immediately above.
            let second = iter.next().expect("two-column collocation row has second");
            collocations.insert((first, second));
        }

        let raw_ortho = decode_int_map(&files.ortho_context)?;
        let mut ortho_context = BTreeMap::new();
        for (word, mask_i64) in raw_ortho {
            let mask_u32 = u32::try_from(mask_i64).map_err(|_| {
                NltkError::domain(
                    "tokenize",
                    format!(
                        "punkt_tab `{FILE_ORTHO_CONTEXT}` has out-of-range orthographic mask `{mask_i64}` for `{word}`"
                    ),
                )
            })?;
            ortho_context.insert(word, mask_u32);
        }

        Ok(PunktParameters {
            abbrev_types,
            collocations,
            sent_starters,
            ortho_context,
        })
    }

    /// Encode [`PunktParameters`] deterministically into a [`PunktTabFiles`] bundle.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn encode(&self, params: &PunktParameters) -> Result<PunktTabFiles> {
        let abbrev_types = encode_string_set(&params.abbrev_types)?;
        let sent_starters = encode_string_set(&params.sent_starters)?;

        let colloc_rows: Vec<[&str; 2]> = params
            .collocations
            .iter()
            .map(|(a, b)| [a.as_str(), b.as_str()])
            .collect();
        let collocations = encode_table(&colloc_rows)?;

        let ortho_i64: BTreeMap<String, i64> = params
            .ortho_context
            .iter()
            .map(|(k, &v)| (k.clone(), i64::from(v)))
            .collect();
        let ortho_context = encode_int_map(&ortho_i64)?;

        Ok(PunktTabFiles {
            abbrev_types,
            sent_starters,
            collocations,
            ortho_context,
        })
    }
}

/// Load a `punkt_tab` language model through `finder` after pre-validating `language`.
pub(super) fn load_punkt_params_from_finder(
    finder: &DataFinder,
    language: &str,
) -> Result<PunktParameters> {
    validate_punkt_language(language)?;

    let lang_resource = format!("tokenizers/punkt_tab/{language}/");
    let lang_pointer = finder.find(&lang_resource)?;

    let files = match lang_pointer {
        PathPointer::FileSystem(fs_ptr) => {
            if !fs_ptr.path().is_dir() {
                return Err(NltkError::domain(
                    "tokenize",
                    format!(
                        "punkt_tab language resource `{lang_resource}` resolved to a non-directory path"
                    ),
                ));
            }
            let scoped = DataFinder::new(vec![fs_ptr.path().to_path_buf()])
                .with_archive_limits(*finder.archive_limits());
            read_four_files(&scoped, "")?
        }
        PathPointer::Zip(zip_ptr) => {
            let prefix = zip_ptr.entry().trim_end_matches('/');
            let scoped = DataFinder::new(vec![zip_ptr.archive_path().to_path_buf()])
                .with_archive_limits(*finder.archive_limits());
            read_four_files(&scoped, prefix)?
        }
        _ => {
            return Err(NltkError::security_violation(
                SecurityErrorKind::PathTraversal,
                format!("unsupported PathPointer backend for `{lang_resource}`"),
            ));
        }
    };

    PunktDecoder::new().decode(&files)
}

fn read_four_files(scoped_finder: &DataFinder, prefix: &str) -> Result<PunktTabFiles> {
    let join = |name: &str| {
        if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}/{name}")
        }
    };

    Ok(PunktTabFiles {
        abbrev_types: scoped_finder.load_text(&join(FILE_ABBREV_TYPES))?,
        sent_starters: scoped_finder.load_text(&join(FILE_SENT_STARTERS))?,
        collocations: scoped_finder.load_text(&join(FILE_COLLOCATIONS))?,
        ortho_context: scoped_finder.load_text(&join(FILE_ORTHO_CONTEXT))?,
    })
}
