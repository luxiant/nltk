//! Stateless, thread-safe POS tagset mapping (`TagsetMapping`, `map_tag*`).

use std::collections::BTreeMap;

use nltk_resf_infra::data::{ArchiveLimits, DataFinder};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

/// The 12 coarse tags of the Petrov, Das & McDonald (2012) Universal POS tagset.
pub const UNIVERSAL_TAGS: [&str; 12] = [
    "VERB", "NOUN", "PRON", "ADJ", "ADV", "ADP", "CONJ", "DET", "NUM", "PRT", "X", ".",
];

/// Fallback tag returned when an unknown fine tag is mapped to `"universal"`.
pub const UNIVERSAL_UNKNOWN_TAG: &str = "X";

/// Fallback tag returned when an unknown fine tag is mapped to a non-universal tagset.
pub const DEFAULT_UNKNOWN_TAG: &str = "UNK";

const UNIVERSAL_DATA_PREFIX: &str = "taggers/universal_tagset";
const MAX_TAGSET_NAME_LEN: usize = 64;

const RU_RNC_NEW_UNIVERSAL: [(&str, &str); 17] = [
    ("A", "ADJ"),
    ("A-PRO", "PRON"),
    ("ADV", "ADV"),
    ("ADV-PRO", "PRON"),
    ("ANUM", "ADJ"),
    ("CONJ", "CONJ"),
    ("INTJ", "X"),
    ("NONLEX", "."),
    ("NUM", "NUM"),
    ("PARENTH", "PRT"),
    ("PART", "PRT"),
    ("PR", "ADP"),
    ("PRAEDIC", "PRT"),
    ("PRAEDIC-PRO", "PRON"),
    ("S", "NOUN"),
    ("S-PRO", "PRON"),
    ("V", "VERB"),
];

// DD:F-3 — Immutable Send + Sync BTreeMap tagset mapping with zero global mutable cache.
// DD:DQ-104 — Implement stateless 3-tier TagsetMapping (from_tsv, load, from_env) and map_tag*.
/// Immutable mapping from a source POS tagset to a target POS tagset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagsetMapping {
    source: String,
    target: String,
    entries: BTreeMap<String, String>,
    unknown_tag: String,
    identity: bool,
}

impl TagsetMapping {
    /// Construct an identity mapping where every tag maps to itself (`source == target`).
    pub fn identity(tagset: impl Into<String>) -> Self {
        let name = tagset.into();
        Self {
            source: name.clone(),
            target: name,
            entries: BTreeMap::new(),
            unknown_tag: DEFAULT_UNKNOWN_TAG.to_owned(),
            identity: true,
        }
    }

    /// Return the embedded Russian National Corpus (`"ru-rnc-new"`) to `"universal"` mapping.
    ///
    /// Matches NLTK's built-in table for `"ru-rnc-new"`, which is not shipped as a `.map` file
    /// inside `universal_tagset.zip`.
    pub fn ru_rnc_new_universal() -> Self {
        let mut entries = BTreeMap::new();
        for (fine, coarse) in RU_RNC_NEW_UNIVERSAL {
            entries.insert(fine.to_owned(), coarse.to_owned());
        }
        Self {
            source: "ru-rnc-new".to_owned(),
            target: "universal".to_owned(),
            entries,
            unknown_tag: UNIVERSAL_UNKNOWN_TAG.to_owned(),
            identity: false,
        }
    }

    /// Parse a tagset mapping from TSV text (`fine\tcoarse` per line).
    ///
    /// Each line is trimmed before splitting on `'\t'` so trailing tabs (as in `ru-rnc.map`)
    /// and CRLF line endings are accepted cleanly. When `target == "universal"`, every coarse
    /// tag is validated against [`UNIVERSAL_TAGS`] and duplicate fine tags are rejected with
    /// [`NltkError::Domain`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_tsv(
        source: impl Into<String>,
        target: impl Into<String>,
        tsv: &str,
    ) -> Result<Self> {
        let source_str = source.into();
        let target_str = target.into();
        let is_universal = target_str == "universal";
        let mut entries = BTreeMap::new();

        for (line_idx, raw_line) in tsv.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split('\t');
            let Some(fine) = parts.next() else {
                continue;
            };
            let Some(coarse) = parts.next() else {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "malformed tagset mapping line {} in `{source_str}`: expected two tab-separated columns",
                        line_idx + 1
                    ),
                ));
            };
            if parts.next().is_some() {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "malformed tagset mapping line {} in `{source_str}`: unexpected extra tab column",
                        line_idx + 1
                    ),
                ));
            }
            if is_universal && !UNIVERSAL_TAGS.contains(&coarse) {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "unexpected coarse universal tag `{coarse}` on line {} of `{source_str}`",
                        line_idx + 1
                    ),
                ));
            }
            if entries.contains_key(fine) {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "duplicate source tag `{fine}` on line {} of `{source_str}`",
                        line_idx + 1
                    ),
                ));
            }
            entries.insert(fine.to_owned(), coarse.to_owned());
        }

        let unknown_tag = if is_universal {
            UNIVERSAL_UNKNOWN_TAG.to_owned()
        } else {
            DEFAULT_UNKNOWN_TAG.to_owned()
        };

        Ok(Self {
            source: source_str,
            target: target_str,
            entries,
            unknown_tag,
            identity: false,
        })
    }

    /// Load a tagset mapping from `finder` (`taggers/universal_tagset/<source>.map`).
    ///
    /// Supports NLTK aliases (`"wsj"` -> `"en-ptb"`, `"brown"` -> `"en-brown"`), embedded
    /// `"ru-rnc-new"` -> `"universal"`, and identity mappings when `source == target`.
    /// Rejects path-traversal segments in `source` before touching `finder`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn load(finder: &DataFinder, source: &str, target: &str) -> Result<Self> {
        if source.is_empty() || source.trim().is_empty() {
            return Err(NltkError::invalid_argument(
                "source",
                "source tagset name must not be empty",
            ));
        }
        if target.is_empty() || target.trim().is_empty() {
            return Err(NltkError::invalid_argument(
                "target",
                "target tagset name must not be empty",
            ));
        }
        if source == target {
            return Ok(Self::identity(source));
        }

        if target != "universal" {
            return Ok(Self {
                source: source.to_owned(),
                target: target.to_owned(),
                entries: BTreeMap::new(),
                unknown_tag: DEFAULT_UNKNOWN_TAG.to_owned(),
                identity: false,
            });
        }

        let normalized = normalize_universal_source(source);
        if normalized == "ru-rnc-new" {
            return Ok(Self::ru_rnc_new_universal());
        }

        validate_tagset_component(normalized)?;
        let resource = format!("{UNIVERSAL_DATA_PREFIX}/{normalized}.map");
        let pointer = finder.find(&resource)?;
        let bytes = pointer.read_bytes(&ArchiveLimits::default())?;
        let text = String::from_utf8(bytes).map_err(|err| {
            NltkError::serialization(
                "tagset_mapping",
                format!("non-UTF-8 tagset map `{resource}`: {err}"),
            )
        })?;
        Self::from_tsv(normalized, target, &text)
    }

    /// Load a tagset mapping using [`DataFinder::from_env`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn from_env(source: &str, target: &str) -> Result<Self> {
        let finder = DataFinder::from_env();
        Self::load(&finder, source, target)
    }

    /// Map `source_tag` using this table, returning the configured fallback (`"X"` or `"UNK"`)
    /// when `source_tag` is not present (or returning `source_tag` unchanged for identity maps).
    pub fn map<'a>(&'a self, source_tag: &'a str) -> &'a str {
        if self.identity {
            return source_tag;
        }
        match self.entries.get(source_tag) {
            Some(mapped) => mapped.as_str(),
            None => self.unknown_tag.as_str(),
        }
    }

    /// Return the source tagset name.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Return the target tagset name.
    pub fn target(&self) -> &str {
        &self.target
    }

    /// Return the fallback tag used for unmapped source tags.
    pub fn unknown_tag(&self) -> &str {
        &self.unknown_tag
    }

    /// Return the underlying deterministic `fine -> coarse` lookup map.
    pub fn entries(&self) -> &BTreeMap<String, String> {
        &self.entries
    }
}

/// Map a single tag using a pre-loaded [`TagsetMapping`] (Tier 1 stateless entry point).
pub fn map_tag_with(mapping: &TagsetMapping, source_tag: &str) -> String {
    mapping.map(source_tag).to_owned()
}

/// Map a single tag by loading the table through `finder` (Tier 2 stateless entry point).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
/// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation, security/resource
/// limits, or processing constraints fail.
pub fn map_tag_with_finder(
    finder: &DataFinder,
    source: &str,
    target: &str,
    source_tag: &str,
) -> Result<String> {
    let mapping = TagsetMapping::load(finder, source, target)?;
    Ok(map_tag_with(&mapping, source_tag))
}

/// Map a single tag by loading the table through [`DataFinder::from_env`] (Tier 3 convenience).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
/// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation, security/resource
/// limits, or processing constraints fail.
pub fn map_tag(source: &str, target: &str, source_tag: &str) -> Result<String> {
    let mapping = TagsetMapping::from_env(source, target)?;
    Ok(map_tag_with(&mapping, source_tag))
}

fn normalize_universal_source(source: &str) -> &str {
    match source {
        "wsj" => "en-ptb",
        "brown" => "en-brown",
        other => other,
    }
}

fn validate_tagset_component(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > MAX_TAGSET_NAME_LEN
        || name == "."
        || name == ".."
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("invalid tagset name `{name}`: must be a single safe filename component"),
        ));
    }
    Ok(())
}
