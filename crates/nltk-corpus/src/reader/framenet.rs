//! FrameNet 1.5/1.7 lexical database reader (`FrameNetCorpusReader`) with eager index loading
//! and stateless on-demand safe XML parsing for `frame/`, `lu/`, and `fulltext/` entries.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::redos::BoundedRegex;
use nltk_resf_infra::xml::{XmlElement, parse_xml_with_config};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};

/// Compact index entry parsed from `frameIndex.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameIndexEntry {
    /// Numeric FrameNet frame ID.
    pub id: u32,
    /// Frame name (for example `"Arrest"`).
    pub name: String,
    /// Last modification timestamp, if present.
    pub mdate: Option<String>,
}

/// Frame element (`<FE>`) inside a parsed FrameNet frame XML.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameElement {
    /// Frame element ID.
    pub id: u32,
    /// Frame element name (for example `"Suspect"`).
    pub name: String,
    /// Abbreviation (`abbrev` attribute).
    pub abbrev: String,
    /// Core type (`"Core"`, `"Peripheral"`, `"Extra-Thematic"`, etc.).
    pub core_type: String,
    /// Text definition stripped of XML tags.
    pub definition: String,
    /// Semantic type IDs attached to this FE.
    pub semtype_ids: Vec<u32>,
}

/// Lexical unit summary entry from `luIndex.xml` or a frame XML `<lexUnit>` element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalUnitIndexEntry {
    /// Lexical unit ID.
    pub id: u32,
    /// Lexical unit name (for example `"foresee.v"`).
    pub name: String,
    /// Part of speech (`"V"`, `"N"`, `"A"`, `"ADV"`, etc.).
    pub pos: String,
    /// Owning frame ID.
    pub frame_id: u32,
    /// Owning frame name.
    pub frame_name: String,
    /// Annotation status (`"Finished_Initial"`, `"Created"`, etc.).
    pub status: String,
}

/// Parsed FrameNet frame (`frame/<Name>.xml`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Numeric frame ID.
    pub id: u32,
    /// Frame name.
    pub name: String,
    /// Plain-text frame definition.
    pub definition: String,
    /// Frame elements indexed deterministically by FE name.
    pub fe: BTreeMap<String, FrameElement>,
    /// Lexical units listed in this frame XML, indexed by LU name.
    pub lex_units: BTreeMap<String, LexicalUnitIndexEntry>,
    /// Semantic type IDs attached to this frame.
    pub semtype_ids: Vec<u32>,
    /// Raw parsed XML root element.
    pub xml: XmlElement,
}

/// Single lexeme component of a [`LexicalUnit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lexeme {
    /// Surface lexeme text.
    pub name: String,
    /// Part of speech.
    pub pos: String,
    /// Whether this lexeme is the headword.
    pub headword: bool,
    /// Order index within multiword LUs.
    pub order: usize,
}

/// Detailed FrameNet lexical unit parsed on demand from `lu/lu<ID>.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalUnit {
    /// Lexical unit ID.
    pub id: u32,
    /// Lexical unit name (`lemma.pos`).
    pub name: String,
    /// Part of speech.
    pub pos: String,
    /// Owning frame ID.
    pub frame_id: u32,
    /// Owning frame name.
    pub frame_name: String,
    /// Status string.
    pub status: String,
    /// Plain-text definition.
    pub definition: String,
    /// Total annotated exemplar count, if present.
    pub total_annotated: usize,
    /// Component lexemes.
    pub lexemes: Vec<Lexeme>,
    /// Semantic type IDs attached to this LU.
    pub semtype_ids: Vec<u32>,
}

/// Frame-to-frame relation type from `frRelation.xml` (`<frameRelationType>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRelationType {
    /// Relation type ID.
    pub id: u32,
    /// Relation type name (`"Inheritance"`, `"Using"`, `"Subframe"`, etc.).
    pub name: String,
    /// Label for the super-frame role (for example `"Parent"`).
    pub super_frame_name: String,
    /// Label for the sub-frame role (for example `"Child"`).
    pub sub_frame_name: String,
}

/// Frame-to-frame relation instance from `frRelation.xml` (`<frameRelation>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRelation {
    /// Relation instance ID.
    pub id: u32,
    /// Owning relation type ID.
    pub type_id: u32,
    /// Owning relation type name.
    pub type_name: String,
    /// Super-frame ID.
    pub super_frame_id: u32,
    /// Super-frame name.
    pub super_frame_name: String,
    /// Sub-frame ID.
    pub sub_frame_id: u32,
    /// Sub-frame name.
    pub sub_frame_name: String,
}

/// FE-to-FE relation instance from `frRelation.xml` (`<FERelation>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeRelation {
    /// FE relation ID.
    pub id: u32,
    /// Parent frame relation ID.
    pub frame_relation_id: u32,
    /// Super-FE ID.
    pub super_fe_id: u32,
    /// Super-FE name.
    pub super_fe_name: String,
    /// Sub-FE ID.
    pub sub_fe_id: u32,
    /// Sub-FE name.
    pub sub_fe_name: String,
}

/// Semantic type entry from `semTypes.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemType {
    /// Semantic type ID.
    pub id: u32,
    /// Semantic type name.
    pub name: String,
    /// Abbreviation.
    pub abbrev: String,
    /// Definition text.
    pub definition: String,
    /// Optional parent super-type ID.
    pub super_type_id: Option<u32>,
}

/// Full-text document index entry from `fulltextIndex.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FulltextDocIndexEntry {
    /// Document ID.
    pub id: u32,
    /// Corpus ID.
    pub corp_id: u32,
    /// Corpus name (for example `"PropBank"`).
    pub corp_name: String,
    /// Document short name (for example `"BellRinging"`).
    pub name: String,
    /// Description text.
    pub description: String,
    /// Relative XML filename under `fulltext/`.
    pub filename: String,
}

/// Single label span inside an annotation layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotationLabel {
    /// Label name (`name` attribute).
    pub name: String,
    /// Inclusive character start offset, if present.
    pub start: Option<usize>,
    /// Inclusive character end offset, if present.
    pub end: Option<usize>,
}

/// Annotation set attached to a full-text sentence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnnotationSet {
    /// Annotation set ID.
    pub id: u32,
    /// Status string (for example `"MANUAL"`).
    pub status: String,
    /// Optional LU ID.
    pub lu_id: Option<u32>,
    /// Optional LU name.
    pub lu_name: Option<String>,
    /// Optional frame ID.
    pub frame_id: Option<u32>,
    /// Optional frame name.
    pub frame_name: Option<String>,
    /// Annotation layers keyed by layer name (`"FE"`, `"Target"`, `"GF"`, `"PT"`, `"PENN"`, etc.).
    pub layers: BTreeMap<String, Vec<AnnotationLabel>>,
}

/// Single annotated sentence from a FrameNet full-text document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FulltextSentence {
    /// Sentence ID.
    pub id: u32,
    /// Sentence raw text.
    pub text: String,
    /// Annotation sets for this sentence.
    pub annotation_sets: Vec<AnnotationSet>,
}

/// Parsed FrameNet full-text annotated document (`fulltext/<filename>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FulltextDoc {
    /// Index metadata for this document.
    pub metadata: FulltextDocIndexEntry,
    /// Sentences in document order.
    pub sentences: Vec<FulltextSentence>,
}

// DD:DQ-88 — Preload FrameNet index XMLs and load frame/lu/fulltext XMLs on demand with CWE-22/59 path guards and XXE protection.
/// Thread-safe, stateless-global-free reader for FrameNet 1.5 / 1.7.
#[derive(Debug, Clone)]
pub struct FrameNetCorpusReader {
    base: CorpusBase,
    frames_by_id: BTreeMap<u32, FrameIndexEntry>,
    frame_name_to_id: BTreeMap<String, u32>,
    lus_by_id: BTreeMap<u32, LexicalUnitIndexEntry>,
    docs_by_id: BTreeMap<u32, FulltextDocIndexEntry>,
    relation_types: BTreeMap<u32, FrameRelationType>,
    frame_relations: Vec<FrameRelation>,
    fe_relations: Vec<FeRelation>,
    semtypes_by_id: BTreeMap<u32, SemType>,
}

impl FrameNetCorpusReader {
    /// Construct a [`FrameNetCorpusReader`] over `root` using default [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot) -> Result<Self> {
        Self::with_options(root, CorpusLimits::default())
    }

    /// Construct a [`FrameNetCorpusReader`] over `root` with explicit [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(root: CorpusRoot, limits: CorpusLimits) -> Result<Self> {
        let index_files = [
            "frRelation.xml",
            "frameIndex.xml",
            "fulltextIndex.xml",
            "luIndex.xml",
            "semTypes.xml",
        ];
        let mut present = Vec::new();
        for name in index_files {
            if root.exists(name, &limits)? {
                present.push(name.to_owned());
            }
        }
        let base = CorpusBase::new(
            root,
            FileIdSpec::List(present),
            CorpusEncoding::Utf8.into(),
            limits,
        )?;
        let mut reader = Self {
            base,
            frames_by_id: BTreeMap::new(),
            frame_name_to_id: BTreeMap::new(),
            lus_by_id: BTreeMap::new(),
            docs_by_id: BTreeMap::new(),
            relation_types: BTreeMap::new(),
            frame_relations: Vec::new(),
            fe_relations: Vec::new(),
            semtypes_by_id: BTreeMap::new(),
        };
        reader.load_indexes()?;
        Ok(reader)
    }

    fn parse_strict_xml_optional(&self, fileid: &str) -> Result<Option<XmlElement>> {
        let Some(bytes) = self
            .base
            .root()
            .read_bytes_optional(fileid, self.base.limits())?
        else {
            return Ok(None);
        };
        let raw = CorpusEncoding::Utf8.decode_bytes(&bytes)?;
        let cfg = self.base.limits().xml_parse_config();
        Ok(Some(parse_xml_with_config(&raw, &cfg)?))
    }

    fn load_indexes(&mut self) -> Result<()> {
        if let Some(xml) = self.parse_strict_xml_optional("frameIndex.xml")? {
            for el in xml.find_all("frame") {
                if let (Some(id_s), Some(name)) = (el.attr("ID"), el.attr("name"))
                    && let Ok(id) = id_s.parse::<u32>()
                {
                    let entry = FrameIndexEntry {
                        id,
                        name: name.to_owned(),
                        mdate: el.attr("mDate").map(str::to_owned),
                    };
                    self.frame_name_to_id.insert(name.to_owned(), id);
                    self.frames_by_id.insert(id, entry);
                }
            }
        }

        if let Some(xml) = self.parse_strict_xml_optional("luIndex.xml")? {
            for el in xml.find_all("lu") {
                if let (Some(id_s), Some(name)) = (el.attr("ID"), el.attr("name"))
                    && let Ok(id) = id_s.parse::<u32>()
                {
                    let status = el.attr("status").unwrap_or("").to_owned();
                    if status == "Problem" {
                        continue;
                    }
                    let frame_id = el
                        .attr("frameID")
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0);
                    let entry = LexicalUnitIndexEntry {
                        id,
                        name: name.to_owned(),
                        pos: el.attr("POS").unwrap_or("").to_owned(),
                        frame_id,
                        frame_name: el.attr("frameName").unwrap_or("").to_owned(),
                        status,
                    };
                    self.lus_by_id.insert(id, entry);
                }
            }
        }

        if let Some(xml) = self.parse_strict_xml_optional("fulltextIndex.xml")? {
            for corp in xml.find_all("corpus") {
                let corp_id = corp
                    .attr("ID")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let corp_name = corp.attr("name").unwrap_or("").to_owned();
                let mut docs = corp.find_all("document");
                if docs.is_empty() {
                    docs = corp.find_all("documents/document");
                }
                for doc in docs {
                    if let (Some(id_s), Some(name)) = (doc.attr("ID"), doc.attr("name"))
                        && let Ok(id) = id_s.parse::<u32>()
                    {
                        let description = doc.attr("description").unwrap_or("").to_owned();
                        let filename = doc
                            .attr("filename")
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("{corp_name}__{name}.xml"));
                        self.docs_by_id.insert(
                            id,
                            FulltextDocIndexEntry {
                                id,
                                corp_id,
                                corp_name: corp_name.clone(),
                                name: name.to_owned(),
                                description,
                                filename,
                            },
                        );
                    }
                }
            }
        }

        if let Some(xml) = self.parse_strict_xml_optional("frRelation.xml")? {
            for rtype in xml.find_all("frameRelationType") {
                let Some(type_id) = rtype.attr("ID").and_then(|s| s.parse::<u32>().ok()) else {
                    continue;
                };
                let type_name = rtype.attr("name").unwrap_or("").to_owned();
                let super_label = rtype.attr("superFrameName").unwrap_or("").to_owned();
                let sub_label = rtype.attr("subFrameName").unwrap_or("").to_owned();
                self.relation_types.insert(
                    type_id,
                    FrameRelationType {
                        id: type_id,
                        name: type_name.clone(),
                        super_frame_name: super_label,
                        sub_frame_name: sub_label,
                    },
                );
                for frel in rtype.find_all("frameRelation") {
                    let Some(frel_id) = frel.attr("ID").and_then(|s| s.parse::<u32>().ok()) else {
                        continue;
                    };
                    let sup_id = frel
                        .attr("supID")
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0);
                    let sub_id = frel
                        .attr("subID")
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0);
                    self.frame_relations.push(FrameRelation {
                        id: frel_id,
                        type_id,
                        type_name: type_name.clone(),
                        super_frame_id: sup_id,
                        super_frame_name: frel.attr("superFrameName").unwrap_or("").to_owned(),
                        sub_frame_id: sub_id,
                        sub_frame_name: frel.attr("subFrameName").unwrap_or("").to_owned(),
                    });
                    for ferel in frel.find_all("FERelation") {
                        let Some(fe_id) = ferel.attr("ID").and_then(|s| s.parse::<u32>().ok())
                        else {
                            continue;
                        };
                        self.fe_relations.push(FeRelation {
                            id: fe_id,
                            frame_relation_id: frel_id,
                            super_fe_id: ferel
                                .attr("supID")
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(0),
                            super_fe_name: ferel.attr("superFEName").unwrap_or("").to_owned(),
                            sub_fe_id: ferel
                                .attr("subID")
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(0),
                            sub_fe_name: ferel.attr("subFEName").unwrap_or("").to_owned(),
                        });
                    }
                }
            }
        }

        if let Some(xml) = self.parse_strict_xml_optional("semTypes.xml")? {
            for st in xml.find_all("semType") {
                let Some(id) = st.attr("ID").and_then(|s| s.parse::<u32>().ok()) else {
                    continue;
                };
                let definition = match st.find("definition") {
                    Some(el) => el.text_content(),
                    None => String::new(),
                };
                let super_type_id = st
                    .find("superType")
                    .and_then(|sup| sup.attr("supID"))
                    .and_then(|s| s.parse::<u32>().ok());
                self.semtypes_by_id.insert(
                    id,
                    SemType {
                        id,
                        name: st.attr("name").unwrap_or("").to_owned(),
                        abbrev: st.attr("abbrev").unwrap_or("").to_owned(),
                        definition,
                        super_type_id,
                    },
                );
            }
        }

        Ok(())
    }

    /// Parse and return a [`Frame`] on demand by numeric frame ID.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur.
    pub fn frame_by_id(&self, id: u32) -> Result<Frame> {
        let Some(entry) = self.frames_by_id.get(&id) else {
            return Err(NltkError::domain(
                "corpus",
                format!("unknown FrameNet frame ID {id}"),
            ));
        };
        self.frame_by_name(&entry.name)
    }

    /// Parse and return a [`Frame`] on demand by exact frame name (`frame/<name>.xml`).
    ///
    /// Rejects path traversal components (`..`, separators, Windows drive prefixes) before I/O.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn frame_by_name(&self, name: &str) -> Result<Frame> {
        reject_unsafe_path_component(name, "frame name")?;
        let fileid = format!("frame/{name}.xml");
        let Some(xml) = self.parse_strict_xml_optional(&fileid)? else {
            return Err(NltkError::domain(
                "corpus",
                format!("unknown FrameNet frame `{name}`"),
            ));
        };
        parse_frame_xml(&xml)
    }

    /// Convenience lookup matching FrameNet `frame(id_or_name)`: parses digits as an ID or falls back to name.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur.
    pub fn frame(&self, id_or_name: &str) -> Result<Frame> {
        if let Ok(id) = id_or_name.parse::<u32>() {
            self.frame_by_id(id)
        } else {
            self.frame_by_name(id_or_name)
        }
    }

    /// Return frame index entries whose name matches optional `pattern` (using [`BoundedRegex`]).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn frames(&self, pattern: Option<&str>) -> Result<Vec<FrameIndexEntry>> {
        let re = compile_optional_regex(pattern, self.base.limits())?;
        let mut out = Vec::new();
        for entry in self.frames_by_id.values() {
            if matches_optional_regex(re.as_ref(), &entry.name)? {
                out.push(entry.clone());
            }
        }
        Ok(out)
    }

    /// Return frame index entries containing at least one lexical unit whose name matches `lemma_pattern`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn frames_by_lemma(&self, lemma_pattern: &str) -> Result<Vec<FrameIndexEntry>> {
        let re = BoundedRegex::new(lemma_pattern, self.base.limits().redos_limits)?;
        let mut matched_ids = BTreeSet::new();
        for lu in self.lus_by_id.values() {
            if re.is_match(&lu.name)? {
                matched_ids.insert(lu.frame_id);
            }
        }
        let mut out = Vec::new();
        for fid in matched_ids {
            if let Some(entry) = self.frames_by_id.get(&fid) {
                out.push(entry.clone());
            }
        }
        Ok(out)
    }

    /// Return the pre-indexed metadata for a lexical unit ID without reading `lu/lu<id>.xml`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn lu_basic(&self, id: u32) -> Result<&LexicalUnitIndexEntry> {
        self.lus_by_id.get(&id).ok_or_else(|| {
            NltkError::domain("corpus", format!("unknown FrameNet lexical unit ID {id}"))
        })
    }

    /// Parse and return detailed [`LexicalUnit`] data on demand from `lu/lu<id>.xml`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn lu(&self, id: u32) -> Result<LexicalUnit> {
        let fileid = format!("lu/lu{id}.xml");
        let Some(xml) = self.parse_strict_xml_optional(&fileid)? else {
            return Err(NltkError::domain(
                "corpus",
                format!("unknown FrameNet lexical unit ID {id}"),
            ));
        };
        parse_lu_xml(&xml)
    }

    /// Return lexical unit index entries whose name matches optional `pattern`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lus(&self, pattern: Option<&str>) -> Result<Vec<LexicalUnitIndexEntry>> {
        let re = compile_optional_regex(pattern, self.base.limits())?;
        let mut out = Vec::new();
        for entry in self.lus_by_id.values() {
            if matches_optional_regex(re.as_ref(), &entry.name)? {
                out.push(entry.clone());
            }
        }
        Ok(out)
    }

    /// Return matching [`FrameElement`]s across frames matching `frame_pattern` and FE names matching `fe_pattern`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn fes(
        &self,
        fe_pattern: Option<&str>,
        frame_pattern: Option<&str>,
    ) -> Result<Vec<(String, FrameElement)>> {
        let fe_re = compile_optional_regex(fe_pattern, self.base.limits())?;
        let frame_entries = self.frames(frame_pattern)?;
        let mut out = Vec::new();
        for entry in frame_entries {
            let frame = self.frame_by_name(&entry.name)?;
            for (fe_name, fe) in frame.fe {
                if matches_optional_regex(fe_re.as_ref(), &fe_name)? {
                    out.push((frame.name.clone(), fe));
                }
            }
        }
        Ok(out)
    }

    /// Return all frame relation types (`Inheritance`, `Using`, `Subframe`, etc.).
    pub fn frame_relation_types(&self) -> Vec<FrameRelationType> {
        self.relation_types.values().cloned().collect()
    }

    /// Return frame-to-frame relations filtered optionally by `frame`, `frame2`, and `relation_type`.
    pub fn frame_relations(
        &self,
        frame: Option<&str>,
        frame2: Option<&str>,
        relation_type: Option<&str>,
    ) -> Vec<FrameRelation> {
        self.frame_relations
            .iter()
            .filter(|rel| {
                if let Some(rt) = relation_type
                    && rel.type_name != rt
                {
                    return false;
                }
                match (frame, frame2) {
                    (Some(f1), Some(f2)) => {
                        (rel.super_frame_name == f1 && rel.sub_frame_name == f2)
                            || (rel.super_frame_name == f2 && rel.sub_frame_name == f1)
                    }
                    (Some(f1), None) => rel.super_frame_name == f1 || rel.sub_frame_name == f1,
                    (None, Some(f2)) => rel.super_frame_name == f2 || rel.sub_frame_name == f2,
                    (None, None) => true,
                }
            })
            .cloned()
            .collect()
    }

    /// Return all FE-to-FE relations loaded from `frRelation.xml`.
    pub fn fe_relations(&self) -> &[FeRelation] {
        &self.fe_relations
    }

    /// Return all semantic types loaded from `semTypes.xml`.
    pub fn semtypes(&self) -> Vec<SemType> {
        self.semtypes_by_id.values().cloned().collect()
    }

    /// Look up a [`SemType`] by ID.
    pub fn semtype_by_id(&self, id: u32) -> Option<&SemType> {
        self.semtypes_by_id.get(&id)
    }

    /// Look up a [`SemType`] by exact name or abbreviation.
    pub fn semtype_by_name(&self, name: &str) -> Option<&SemType> {
        self.semtypes_by_id
            .values()
            .find(|st| st.name == name || st.abbrev == name)
    }

    /// Return full-text document index metadata filtered optionally by `name_pattern`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn docs_metadata(&self, name_pattern: Option<&str>) -> Result<Vec<FulltextDocIndexEntry>> {
        let re = compile_optional_regex(name_pattern, self.base.limits())?;
        let mut out = Vec::new();
        for entry in self.docs_by_id.values() {
            if matches_optional_regex(re.as_ref(), &entry.name)?
                || matches_optional_regex(re.as_ref(), &entry.filename)?
            {
                out.push(entry.clone());
            }
        }
        Ok(out)
    }

    /// Parse and return a single full-text document on demand by document ID.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn doc(&self, id: u32) -> Result<FulltextDoc> {
        let Some(meta) = self.docs_by_id.get(&id) else {
            return Err(NltkError::domain(
                "corpus",
                format!("unknown FrameNet document ID {id}"),
            ));
        };
        reject_unsafe_path_component(&meta.filename, "document filename")?;
        let fileid = format!("fulltext/{}", meta.filename);
        let Some(xml) = self.parse_strict_xml_optional(&fileid)? else {
            return Err(NltkError::domain(
                "corpus",
                format!("FrameNet fulltext file `{fileid}` not found"),
            ));
        };
        let sentences = parse_fulltext_sentences(&xml);
        Ok(FulltextDoc {
            metadata: meta.clone(),
            sentences,
        })
    }

    /// Parse and return full-text documents matching optional `name_pattern`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn docs(&self, name_pattern: Option<&str>) -> Result<Vec<FulltextDoc>> {
        let metas = self.docs_metadata(name_pattern)?;
        let mut out = Vec::with_capacity(metas.len());
        for meta in metas {
            out.push(self.doc(meta.id)?);
        }
        Ok(out)
    }

    /// Return all sentences across full-text documents matching optional `doc_pattern`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] or [`NltkError::Domain`] when security or
    /// resource-bound policies or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn sents(&self, doc_pattern: Option<&str>) -> Result<Vec<FulltextSentence>> {
        let docs = self.docs(doc_pattern)?;
        let mut out = Vec::new();
        for doc in docs {
            out.extend(doc.sentences);
        }
        Ok(out)
    }
}

impl CorpusReader for FrameNetCorpusReader {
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

/// Reject traversal, separator, NUL, and Windows drive-qualified components before constructing a FrameNet path.
fn reject_unsafe_path_component(component: &str, label: &str) -> Result<()> {
    if component.is_empty()
        || component == "."
        || component == ".."
        || component.contains('/')
        || component.contains('\\')
        || component.bytes().any(|b| b == 0)
        || component.contains("..")
        || (component.len() >= 2
            && component.as_bytes()[0].is_ascii_alphabetic()
            && component.as_bytes()[1] == b':')
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("invalid FrameNet {label} `{component}`"),
        ));
    }
    Ok(())
}

fn compile_optional_regex(
    pattern: Option<&str>,
    limits: &CorpusLimits,
) -> Result<Option<BoundedRegex>> {
    match pattern {
        None => Ok(None),
        Some(pat) => Ok(Some(BoundedRegex::new(pat, limits.redos_limits)?)),
    }
}

fn matches_optional_regex(re: Option<&BoundedRegex>, text: &str) -> Result<bool> {
    match re {
        None => Ok(true),
        Some(r) => r.is_match(text),
    }
}

fn parse_frame_xml(xml: &XmlElement) -> Result<Frame> {
    let id = xml
        .attr("ID")
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(|| NltkError::domain("corpus", "FrameNet frame XML missing numeric `ID`"))?;
    let name = xml
        .attr("name")
        .ok_or_else(|| NltkError::domain("corpus", "FrameNet frame XML missing `name`"))?
        .to_owned();
    let definition = match xml.find("definition") {
        Some(d) => strip_inline_markup(&d.text_content()),
        None => String::new(),
    };

    let mut fe = BTreeMap::new();
    for fe_el in xml.find_all("FE") {
        let fe_id = fe_el
            .attr("ID")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let fe_name = fe_el.attr("name").unwrap_or("").to_owned();
        let fe_def = match fe_el.find("definition") {
            Some(d) => strip_inline_markup(&d.text_content()),
            None => String::new(),
        };
        let semtype_ids = fe_el
            .find_all("semType")
            .into_iter()
            .filter_map(|s| s.attr("ID").and_then(|v| v.parse::<u32>().ok()))
            .collect();
        fe.insert(
            fe_name.clone(),
            FrameElement {
                id: fe_id,
                name: fe_name,
                abbrev: fe_el.attr("abbrev").unwrap_or("").to_owned(),
                core_type: fe_el.attr("coreType").unwrap_or("").to_owned(),
                definition: fe_def,
                semtype_ids,
            },
        );
    }

    let mut lex_units = BTreeMap::new();
    for lu_el in xml.find_all("lexUnit") {
        let status = lu_el.attr("status").unwrap_or("").to_owned();
        if status == "Problem" {
            continue;
        }
        let lu_id = lu_el
            .attr("ID")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let lu_name = lu_el.attr("name").unwrap_or("").to_owned();
        lex_units.insert(
            lu_name.clone(),
            LexicalUnitIndexEntry {
                id: lu_id,
                name: lu_name,
                pos: lu_el.attr("POS").unwrap_or("").to_owned(),
                frame_id: id,
                frame_name: name.clone(),
                status,
            },
        );
    }

    let semtype_ids = xml
        .find_all("semType")
        .into_iter()
        .filter_map(|s| s.attr("ID").and_then(|v| v.parse::<u32>().ok()))
        .collect();

    Ok(Frame {
        id,
        name,
        definition,
        fe,
        lex_units,
        semtype_ids,
        xml: xml.clone(),
    })
}

fn parse_lu_xml(xml: &XmlElement) -> Result<LexicalUnit> {
    let id = xml
        .attr("ID")
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(|| NltkError::domain("corpus", "FrameNet LU XML missing numeric `ID`"))?;
    let name = xml
        .attr("name")
        .ok_or_else(|| NltkError::domain("corpus", "FrameNet LU XML missing `name`"))?
        .to_owned();
    let pos = xml.attr("POS").unwrap_or("").to_owned();
    let frame_id = xml
        .attr("frameID")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let frame_name = xml.attr("frame").unwrap_or("").to_owned();
    let status = xml.attr("status").unwrap_or("").to_owned();
    let total_annotated = xml
        .attr("totalAnnotated")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let definition = match xml.find("definition") {
        Some(d) => strip_inline_markup(&d.text_content()),
        None => String::new(),
    };

    let lexemes = xml
        .find_all("lexeme")
        .into_iter()
        .enumerate()
        .map(|(idx, lx)| Lexeme {
            name: lx.attr("name").unwrap_or("").to_owned(),
            pos: lx.attr("POS").unwrap_or("").to_owned(),
            headword: lx.attr("headword") == Some("true"),
            order: lx
                .attr("order")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(idx + 1),
        })
        .collect();

    let semtype_ids = xml
        .find_all("semType")
        .into_iter()
        .filter_map(|s| s.attr("ID").and_then(|v| v.parse::<u32>().ok()))
        .collect();

    Ok(LexicalUnit {
        id,
        name,
        pos,
        frame_id,
        frame_name,
        status,
        definition,
        total_annotated,
        lexemes,
        semtype_ids,
    })
}

fn parse_fulltext_sentences(xml: &XmlElement) -> Vec<FulltextSentence> {
    let mut out = Vec::new();
    for sent in xml.find_all("sentence") {
        let id = sent
            .attr("ID")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let text = match sent.find("text") {
            Some(el) => el.text_content(),
            None => String::new(),
        };
        let mut annotation_sets = Vec::new();
        for aset in sent.find_all("annotationSet") {
            let aset_id = aset
                .attr("ID")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            let mut layers: BTreeMap<String, Vec<AnnotationLabel>> = BTreeMap::new();
            for layer in aset.find_all("layer") {
                let layer_name = layer.attr("name").unwrap_or("").to_owned();
                let labels: Vec<AnnotationLabel> = layer
                    .find_all("label")
                    .into_iter()
                    .map(|l| AnnotationLabel {
                        name: l.attr("name").unwrap_or("").to_owned(),
                        start: l.attr("start").and_then(|s| s.parse::<usize>().ok()),
                        end: l.attr("end").and_then(|s| s.parse::<usize>().ok()),
                    })
                    .collect();
                layers.insert(layer_name, labels);
            }
            annotation_sets.push(AnnotationSet {
                id: aset_id,
                status: aset.attr("status").unwrap_or("").to_owned(),
                lu_id: aset.attr("luID").and_then(|s| s.parse::<u32>().ok()),
                lu_name: aset.attr("luName").map(str::to_owned),
                frame_id: aset.attr("frameID").and_then(|s| s.parse::<u32>().ok()),
                frame_name: aset.attr("frameName").map(str::to_owned),
                layers,
            });
        }
        out.push(FulltextSentence {
            id,
            text,
            annotation_sets,
        });
    }
    out
}

/// Remove FrameNet's escaped inline `<def-root>`, `<fen>`, `<ex>`, `<t>` tags from definition text linearly.
fn strip_inline_markup(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_owned()
}
