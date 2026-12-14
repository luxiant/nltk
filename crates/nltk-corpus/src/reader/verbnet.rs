//! VerbNet verb lexicon reader (`VerbNetCorpusReader`, `VerbNetClass`, thematic roles, frames, and `pprint`).

use std::collections::BTreeMap;

use nltk_resf_infra::xml::{XmlElement, parse_xml_with_config};
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};

/// VerbNet versions supported by [`VerbNetCorpusReader`].
pub const SUPPORTED_VERBNET_VERSIONS: [&str; 3] = ["2.1", "3.2", "3.3"];

/// Selectional or syntactic restriction (`Value` + `type`) on a VerbNet role or syntax element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetRestriction {
    /// Polarity or operator value (`"+"`, `"-"`, etc.).
    pub value: String,
    /// Restriction feature type (for example `"animate"`, `"concrete"`).
    pub restr_type: String,
}

/// Thematic role participating in a VerbNet class (`THEMROLES/THEMROLE`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetThemRole {
    /// Thematic role name (for example `"Agent"`, `"Theme"`).
    pub role_type: String,
    /// Selectional restrictions attached to this role.
    pub modifiers: Vec<VerbNetRestriction>,
}

/// Single syntactic constituent inside a VerbNet frame's `SYNTAX` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetSyntaxElement {
    /// XML element tag (`"NP"`, `"VERB"`, `"PREP"`, `"LEX"`, `"ADJ"`, etc.).
    pub pos_tag: String,
    /// Optional `value` attribute.
    pub value: String,
    /// Selectional restrictions (`SELRESTRS/SELRESTR`).
    pub selrestrs: Vec<VerbNetRestriction>,
    /// Syntactic restrictions (`SYNRESTRS/SYNRESTR`).
    pub synrestrs: Vec<VerbNetRestriction>,
}

/// Argument of a semantic predicate inside a VerbNet frame (`SEMANTICS/PRED/ARGS/ARG`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetSemanticArg {
    /// Argument type (`"Event"`, `"ThemRole"`, `"Constant"`, etc.).
    pub arg_type: String,
    /// Argument value (`"e1"`, `"Agent"`, etc.).
    pub value: String,
}

/// Semantic predicate inside a VerbNet frame (`SEMANTICS/PRED`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetSemanticPred {
    /// Predicate name (`value` attribute).
    pub predicate_value: String,
    /// Ordered arguments.
    pub arguments: Vec<VerbNetSemanticArg>,
    /// Whether the predicate is negated (`bool="!"`).
    pub negated: bool,
}

/// Syntactic and semantic frame inside a VerbNet class (`FRAMES/FRAME`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetFrame {
    /// Primary frame description (`DESCRIPTION/@primary`).
    pub primary_description: String,
    /// Secondary frame description (`DESCRIPTION/@secondary`).
    pub secondary_description: String,
    /// First example sentence (`EXAMPLES/EXAMPLE`).
    pub example: String,
    /// Syntactic slot sequence.
    pub syntax: Vec<VerbNetSyntaxElement>,
    /// Semantic predicates.
    pub semantics: Vec<VerbNetSemanticPred>,
}

/// Member verb entry inside a VerbNet class (`MEMBERS/MEMBER`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetMember {
    /// Verb lemma (`name` attribute).
    pub name: String,
    /// WordNet sense identifiers listed in the `wn` attribute.
    pub wordnetids: Vec<String>,
}

/// Structured representation of a VerbNet class or subclass (`VNCLASS` / `VNSUBCLASS`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerbNetClass {
    /// Full VerbNet class ID (for example `"put-9.1"` or `"put-9.1-1"`).
    pub id: String,
    /// Direct member verbs.
    pub members: Vec<VerbNetMember>,
    /// Thematic roles.
    pub themroles: Vec<VerbNetThemRole>,
    /// Direct frames.
    pub frames: Vec<VerbNetFrame>,
    /// Direct subclass IDs.
    pub subclasses: Vec<String>,
}

// DD:DQ-88 — Implement VerbNetCorpusReader with safe XML indexing, dash-style longid/shortid handling, and opt-in external DOCTYPE parsing.
/// Thread-safe, stateless-global-free reader for VerbNet 2.1 / 3.2 / 3.3 XML files.
#[derive(Debug, Clone)]
pub struct VerbNetCorpusReader {
    base: CorpusBase,
    version: String,
    lemma_to_class: BTreeMap<String, Vec<String>>,
    wordnet_to_class: BTreeMap<String, Vec<String>>,
    class_to_fileid: BTreeMap<String, String>,
    shortid_to_longid: BTreeMap<String, String>,
}

impl VerbNetCorpusReader {
    /// Construct a [`VerbNetCorpusReader`] for VerbNet `"2.1"` with default limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, "2.1", CorpusLimits::default())
    }

    /// Construct a [`VerbNetCorpusReader`] with an explicit version (`"2.1"`, `"3.2"`, `"3.3"`) and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        version: &str,
        limits: CorpusLimits,
    ) -> Result<Self> {
        if !SUPPORTED_VERBNET_VERSIONS.contains(&version) {
            return Err(NltkError::invalid_argument(
                "version",
                format!(
                    "VerbNet version `{version}` is not supported; supported versions: {:?}",
                    SUPPORTED_VERBNET_VERSIONS
                ),
            ));
        }
        let base = CorpusBase::new(root, fileids, CorpusEncoding::Utf8.into(), limits)?;
        let mut reader = Self {
            base,
            version: version.to_owned(),
            lemma_to_class: BTreeMap::new(),
            wordnet_to_class: BTreeMap::new(),
            class_to_fileid: BTreeMap::new(),
            shortid_to_longid: BTreeMap::new(),
        };
        reader.build_index()?;
        Ok(reader)
    }

    /// Return the configured VerbNet version string.
    pub fn version(&self) -> &str {
        &self.version
    }

    fn parse_xml_file(&self, fileid: &str) -> Result<XmlElement> {
        let raw = self.base.read_file_text(fileid)?;
        let cfg = self.base.limits().xml_parse_config_with_external_doctype();
        parse_xml_with_config(&raw, &cfg)
    }

    fn build_index(&mut self) -> Result<()> {
        let files = self.base.fileids().to_vec();
        for fileid in files {
            let root = self.parse_xml_file(&fileid)?;
            self.index_class_tree(&root, &fileid, 0)?;
        }
        Ok(())
    }

    fn index_class_tree(&mut self, elem: &XmlElement, fileid: &str, depth: usize) -> Result<()> {
        if depth > self.base.limits().max_xml_depth {
            return Err(NltkError::domain(
                "corpus",
                format!(
                    "VNSUBCLASS nesting depth exceeded max_xml_depth ({})",
                    self.base.limits().max_xml_depth
                ),
            ));
        }
        let Some(class_id) = elem.attr("ID") else {
            return Err(NltkError::domain(
                "corpus",
                format!(
                    "VerbNet element `<{}>` in `{fileid}` is missing `ID` attribute",
                    elem.name
                ),
            ));
        };
        let long = class_id.to_owned();
        let short = extract_shortid(&long)?;
        self.class_to_fileid.insert(long.clone(), fileid.to_owned());
        self.shortid_to_longid.insert(short, long.clone());

        for member in elem.find_all("MEMBERS/MEMBER") {
            if let Some(raw_name) = member.attr("name") {
                let name = raw_name.strip_prefix('?').unwrap_or(raw_name).to_owned();
                self.lemma_to_class
                    .entry(name)
                    .or_default()
                    .push(long.clone());
            }
            if let Some(wn_attr) = member.attr("wn") {
                for wn in wn_attr.split_whitespace() {
                    self.wordnet_to_class
                        .entry(wn.to_owned())
                        .or_default()
                        .push(long.clone());
                }
            }
        }

        for sub in elem.find_all("SUBCLASSES/VNSUBCLASS") {
            self.index_class_tree(sub, fileid, depth + 1)?;
        }
        Ok(())
    }

    /// Map a short VerbNet class ID (for example `"37.10"` or `"114-1"`) to its full long ID
    /// (for example `"confess-37.10"` or `"act-114-1"`). Passes through valid long IDs unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn longid(&self, id: &str) -> Result<String> {
        if is_valid_longid(id) {
            return Ok(id.to_owned());
        }
        if !is_valid_shortid(id) {
            return Err(NltkError::domain(
                "corpus",
                format!("vnclass identifier `{id}` not found"),
            ));
        }
        self.shortid_to_longid.get(id).cloned().ok_or_else(|| {
            NltkError::domain("corpus", format!("vnclass identifier `{id}` not found"))
        })
    }

    /// Map a long VerbNet class ID (for example `"act-114-1"`) to its short numeric ID (`"114-1"`).
    /// Passes through valid short IDs unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn shortid(&self, id: &str) -> Result<String> {
        extract_shortid(id)
    }

    /// Return all sorted verb lemmas across VerbNet, or direct members of `vnclass` if specified.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn lemmas(&self, vnclass: Option<&str>) -> Result<Vec<String>> {
        match vnclass {
            None => Ok(self.lemma_to_class.keys().cloned().collect()),
            Some(cid) => {
                let xml = self.vnclass_xml(cid)?;
                Ok(xml
                    .find_all("MEMBERS/MEMBER")
                    .into_iter()
                    .filter_map(|m| m.attr("name").map(str::to_owned))
                    .collect())
            }
        }
    }

    /// Return all sorted WordNet IDs across VerbNet, or those inside `vnclass` if specified.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn wordnetids(&self, vnclass: Option<&str>) -> Result<Vec<String>> {
        match vnclass {
            None => Ok(self.wordnet_to_class.keys().cloned().collect()),
            Some(cid) => {
                let xml = self.vnclass_xml(cid)?;
                let mut out = Vec::new();
                for member in xml.find_all("MEMBERS/MEMBER") {
                    if let Some(wn_attr) = member.attr("wn") {
                        out.extend(wn_attr.split_whitespace().map(str::to_owned));
                    }
                }
                Ok(out)
            }
        }
    }

    /// Return VerbNet class IDs filtered optionally by `lemma`, `wordnetid`, `fileid`, or parent `classid`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn classids(
        &self,
        lemma: Option<&str>,
        wordnetid: Option<&str>,
        fileid: Option<&str>,
        classid: Option<&str>,
    ) -> Result<Vec<String>> {
        if let Some(fid) = fileid {
            return Ok(self
                .class_to_fileid
                .iter()
                .filter_map(|(c, f)| if f == fid { Some(c.clone()) } else { None })
                .collect());
        }
        if let Some(lem) = lemma {
            return Ok(match self.lemma_to_class.get(lem) {
                Some(v) => v.clone(),
                None => Vec::new(),
            });
        }
        if let Some(wn) = wordnetid {
            return Ok(match self.wordnet_to_class.get(wn) {
                Some(v) => v.clone(),
                None => Vec::new(),
            });
        }
        if let Some(cid) = classid {
            let xml = self.vnclass_xml(cid)?;
            return Ok(xml
                .find_all("SUBCLASSES/VNSUBCLASS")
                .into_iter()
                .filter_map(|s| s.attr("ID").map(str::to_owned))
                .collect());
        }
        Ok(self.class_to_fileid.keys().cloned().collect())
    }

    /// Return the fileid owning a given VerbNet class ID (long or short).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn fileid_for_class(&self, classid: &str) -> Result<String> {
        let long = self.longid(classid)?;
        self.class_to_fileid.get(&long).cloned().ok_or_else(|| {
            NltkError::domain("corpus", format!("unknown VerbNet class `{classid}`"))
        })
    }

    /// Parse and return the [`XmlElement`] for a VerbNet fileid, long class ID, or short class ID.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn vnclass_xml(&self, fileid_or_classid: &str) -> Result<XmlElement> {
        if self.base.fileids().iter().any(|f| f == fileid_or_classid) {
            return self.parse_xml_file(fileid_or_classid);
        }
        let long = self.longid(fileid_or_classid)?;
        let Some(fileid) = self.class_to_fileid.get(&long) else {
            return Err(NltkError::domain(
                "corpus",
                format!("unknown VerbNet identifier `{fileid_or_classid}`"),
            ));
        };
        let tree = self.parse_xml_file(fileid)?;
        if tree.attr("ID") == Some(long.as_str()) {
            return Ok(tree);
        }
        find_subclass_by_id(&tree, &long).cloned().ok_or_else(|| {
            NltkError::domain(
                "corpus",
                format!("subclass `{long}` not found inside `{fileid}`"),
            )
        })
    }

    /// Parse and return a structured [`VerbNetClass`] for a fileid, long ID, or short ID.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn vnclass(&self, fileid_or_classid: &str) -> Result<VerbNetClass> {
        let xml = self.vnclass_xml(fileid_or_classid)?;
        Ok(parse_vnclass_struct(&xml))
    }

    /// Return direct subclass IDs of `vnclass`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn subclasses(&self, vnclass: &str) -> Result<Vec<String>> {
        Ok(self.vnclass(vnclass)?.subclasses)
    }

    /// Return thematic roles of `vnclass`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn themroles(&self, vnclass: &str) -> Result<Vec<VerbNetThemRole>> {
        Ok(self.vnclass(vnclass)?.themroles)
    }

    /// Return syntactic/semantic frames of `vnclass`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn frames(&self, vnclass: &str) -> Result<Vec<VerbNetFrame>> {
        Ok(self.vnclass(vnclass)?.frames)
    }

    /// Format a human-readable summary of a VerbNet class (`pprint`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn pprint(&self, vnclass: &str) -> Result<String> {
        let vc = self.vnclass(vnclass)?;
        let mut out = String::new();
        out.push_str(&vc.id);
        out.push('\n');

        let subs = if vc.subclasses.is_empty() {
            "(none)".to_owned()
        } else {
            vc.subclasses.join(" ")
        };
        out.push_str(&format!("  Subclasses: {subs}\n"));

        let members = if vc.members.is_empty() {
            "(none)".to_owned()
        } else {
            vc.members
                .iter()
                .map(|m| m.name.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        };
        out.push_str(&format!("  Members: {members}\n"));

        out.push_str("  Thematic roles:\n");
        for role in &vc.themroles {
            out.push_str("    * ");
            out.push_str(&role.role_type);
            if !role.modifiers.is_empty() {
                let mods: Vec<String> = role
                    .modifiers
                    .iter()
                    .map(|m| format!("{}{}", m.value, m.restr_type))
                    .collect();
                out.push_str(&format!("[{}]", mods.join(" ")));
            }
            out.push('\n');
        }

        out.push_str("  Frames:\n");
        for frame in &vc.frames {
            out.push_str("    ");
            out.push_str(&frame.primary_description);
            if !frame.secondary_description.is_empty() {
                out.push_str(&format!(" ({})", frame.secondary_description));
            }
            out.push('\n');
            if !frame.example.is_empty() {
                out.push_str(&format!("      Example: {}\n", frame.example));
            }
            let syn: Vec<String> = frame
                .syntax
                .iter()
                .map(|el| {
                    let mut mods = Vec::new();
                    if !el.value.is_empty() {
                        mods.push(el.value.clone());
                    }
                    for r in el.selrestrs.iter().chain(el.synrestrs.iter()) {
                        mods.push(format!("{}{}", r.value, r.restr_type));
                    }
                    if mods.is_empty() {
                        el.pos_tag.clone()
                    } else {
                        format!("{}[{}]", el.pos_tag, mods.join(" "))
                    }
                })
                .collect();
            out.push_str(&format!("      Syntax: {}\n", syn.join(" ")));
            out.push_str("      Semantics:\n");
            for pred in &frame.semantics {
                let args: Vec<&str> = pred.arguments.iter().map(|a| a.value.as_str()).collect();
                let neg = if pred.negated { "¬" } else { "" };
                out.push_str(&format!(
                    "        * {neg}{}({})\n",
                    pred.predicate_value,
                    args.join(", ")
                ));
            }
        }
        if out.ends_with('\n') {
            out.pop();
        }
        Ok(out)
    }
}

impl CorpusReader for VerbNetCorpusReader {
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

fn find_subclass_by_id<'a>(root: &'a XmlElement, target_id: &str) -> Option<&'a XmlElement> {
    let mut stack: Vec<&'a XmlElement> = vec![root];
    while let Some(el) = stack.pop() {
        for sub in el.find_all("SUBCLASSES/VNSUBCLASS") {
            if sub.attr("ID") == Some(target_id) {
                return Some(sub);
            }
            stack.push(sub);
        }
    }
    None
}

fn parse_vnclass_struct(elem: &XmlElement) -> VerbNetClass {
    let id = elem.attr("ID").unwrap_or("").to_owned();
    let members = elem
        .find_all("MEMBERS/MEMBER")
        .into_iter()
        .map(|m| VerbNetMember {
            name: m.attr("name").unwrap_or("").to_owned(),
            wordnetids: match m.attr("wn") {
                Some(w) => w.split_whitespace().map(str::to_owned).collect(),
                None => Vec::new(),
            },
        })
        .collect();

    let themroles = elem
        .find_all("THEMROLES/THEMROLE")
        .into_iter()
        .map(|r| VerbNetThemRole {
            role_type: r.attr("type").unwrap_or("").to_owned(),
            modifiers: r
                .find_all("SELRESTRS/SELRESTR")
                .into_iter()
                .map(|sr| VerbNetRestriction {
                    value: sr.attr("Value").unwrap_or("").to_owned(),
                    restr_type: sr.attr("type").unwrap_or("").to_owned(),
                })
                .collect(),
        })
        .collect();

    let frames = elem
        .find_all("FRAMES/FRAME")
        .into_iter()
        .map(|f| {
            let desc = f.find("DESCRIPTION");
            let primary_description = desc
                .and_then(|d| d.attr("primary"))
                .unwrap_or("")
                .to_owned();
            let secondary_description = desc
                .and_then(|d| d.attr("secondary"))
                .unwrap_or("")
                .to_owned();
            let example = match f.find("EXAMPLES/EXAMPLE") {
                Some(e) => e.text_content().trim().to_owned(),
                None => String::new(),
            };

            let syntax = match f.find("SYNTAX") {
                Some(syn_el) => syn_el
                    .children_elements()
                    .map(|elt| VerbNetSyntaxElement {
                        pos_tag: elt.name.clone(),
                        value: elt.attr("value").unwrap_or("").to_owned(),
                        selrestrs: elt
                            .find_all("SELRESTRS/SELRESTR")
                            .into_iter()
                            .map(|sr| VerbNetRestriction {
                                value: sr.attr("Value").unwrap_or("").to_owned(),
                                restr_type: sr.attr("type").unwrap_or("").to_owned(),
                            })
                            .collect(),
                        synrestrs: elt
                            .find_all("SYNRESTRS/SYNRESTR")
                            .into_iter()
                            .map(|sr| VerbNetRestriction {
                                value: sr.attr("Value").unwrap_or("").to_owned(),
                                restr_type: sr.attr("type").unwrap_or("").to_owned(),
                            })
                            .collect(),
                    })
                    .collect(),
                None => Vec::new(),
            };

            let semantics = f
                .find_all("SEMANTICS/PRED")
                .into_iter()
                .map(|pred| VerbNetSemanticPred {
                    predicate_value: pred.attr("value").unwrap_or("").to_owned(),
                    arguments: pred
                        .find_all("ARGS/ARG")
                        .into_iter()
                        .map(|a| VerbNetSemanticArg {
                            arg_type: a.attr("type").unwrap_or("").to_owned(),
                            value: a.attr("value").unwrap_or("").to_owned(),
                        })
                        .collect(),
                    negated: pred.attr("bool") == Some("!"),
                })
                .collect();

            VerbNetFrame {
                primary_description,
                secondary_description,
                example,
                syntax,
                semantics,
            }
        })
        .collect();

    let subclasses = elem
        .find_all("SUBCLASSES/VNSUBCLASS")
        .into_iter()
        .filter_map(|s| s.attr("ID").map(str::to_owned))
        .collect();

    VerbNetClass {
        id,
        members,
        themroles,
        frames,
        subclasses,
    }
}

/// Check if `id` matches VerbNet shortid syntax (`[\d.-]+`).
pub(crate) fn is_valid_shortid(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
        && id.bytes().any(|b| b.is_ascii_digit())
}

/// Decompose a VerbNet longid (`[A-Za-z_]+-[\d.-]+`) into `(prefix, shortid)`.
pub(crate) fn split_longid(id: &str) -> Option<(&str, &str)> {
    let (prefix, short) = id.split_once('-')?;
    if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_') {
        return None;
    }
    if !is_valid_shortid(short) {
        return None;
    }
    Some((prefix, short))
}

fn is_valid_longid(id: &str) -> bool {
    split_longid(id).is_some()
}

fn extract_shortid(id: &str) -> Result<String> {
    if is_valid_shortid(id) {
        return Ok(id.to_owned());
    }
    if let Some((_, short)) = split_longid(id) {
        return Ok(short.to_owned());
    }
    Err(NltkError::domain(
        "corpus",
        format!("vnclass identifier `{id}` not found"),
    ))
}
