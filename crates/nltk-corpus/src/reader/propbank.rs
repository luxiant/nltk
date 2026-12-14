//! PropBank predicate-argument corpus reader (`PropBankCorpusReader`, `PropbankInstance`,
//! `PropbankPointer`, `PropbankInflection`, `PropbankRoleset`).

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;

use nltk_resf_core::tree::{Tree, TreeNode, TreePosition};
use nltk_resf_infra::xml::{XmlElement, parse_xml_with_config};
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::bracket_parse::BracketParseCorpusReader;

/// Strip the Penn Treebank section prefix (`"wsj/00/wsj_0001.mrg"` -> `"wsj_0001.mrg"`).
pub fn strip_wsj_prefix(fileid: &str) -> String {
    if let Some(rest) = fileid.strip_prefix("wsj/") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_digit()
            && bytes[1].is_ascii_digit()
            && bytes[2] == b'/'
        {
            return rest[3..].to_owned();
        }
    }
    fileid.to_owned()
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-88 — Model PropBank single, split, and chain constituent tree pointers safely.
/// Tree constituent pointer used in PropBank (and NomBank) predicate-argument annotations.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PropbankPointer {
    /// Single constituent pointer (`<wordnum>:<height>`).
    Tree {
        /// 0-based leaf token index (including traces/empty elements).
        wordnum: usize,
        /// Number of parent edges above the terminal node.
        height: usize,
    },
    /// Discontinuous split constituent (`p1,p2,...`).
    Split(Vec<PropbankPointer>),
    /// Trace chain (`p1*p2*...`).
    Chain(Vec<PropbankPointer>),
}

impl PropbankPointer {
    /// Parse a PropBank pointer string (`"16:0"`, `"22:1,24:0"`, `"22:1,24:0,25:1*27:0"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse(raw: &str) -> Result<Self> {
        if raw.is_empty() {
            return Err(NltkError::domain("corpus", "empty propbank pointer"));
        }
        if raw.contains('*') {
            let mut pieces = Vec::new();
            for part in raw.split('*') {
                pieces.push(Self::parse(part)?);
            }
            return Ok(Self::Chain(pieces));
        }
        if raw.contains(',') {
            let mut pieces = Vec::new();
            for part in raw.split(',') {
                pieces.push(Self::parse(part)?);
            }
            return Ok(Self::Split(pieces));
        }
        let Some((w_str, h_str)) = raw.split_once(':') else {
            return Err(NltkError::domain(
                "corpus",
                format!("bad propbank pointer `{raw}`"),
            ));
        };
        let wordnum = w_str
            .parse::<usize>()
            .map_err(|_| NltkError::domain("corpus", format!("bad propbank pointer `{raw}`")))?;
        let height = h_str
            .parse::<usize>()
            .map_err(|_| NltkError::domain("corpus", format!("bad propbank pointer `{raw}`")))?;
        Ok(Self::Tree { wordnum, height })
    }

    /// Return the leading `(wordnum, height)` pair used for deterministic pointer ordering.
    fn lead_key(&self) -> (usize, usize) {
        match self {
            Self::Tree { wordnum, height } => (*wordnum, *height),
            Self::Split(pieces) | Self::Chain(pieces) => {
                pieces.first().map(Self::lead_key).unwrap_or((0, 0))
            }
        }
    }

    /// Compute the [`TreePosition`] inside `tree` for a single [`PropbankPointer::Tree`] pointer.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn treepos(&self, tree: &Tree<String, String>) -> Result<TreePosition> {
        let Self::Tree { wordnum, height } = self else {
            return Err(NltkError::invalid_argument(
                "pointer",
                "treepos() is only defined for single PropbankPointer::Tree pointers",
            ));
        };
        let leaf_pos = tree.leaf_treeposition(*wordnum).ok_or_else(|| {
            NltkError::domain(
                "corpus",
                format!("word index {wordnum} out of bounds for parse tree"),
            )
        })?;
        let keep = leaf_pos.len().checked_sub(*height + 1).ok_or_else(|| {
            NltkError::domain(
                "corpus",
                format!("pointer height {height} exceeds depth of word {wordnum}"),
            )
        })?;
        Ok(TreePosition::from(leaf_pos.as_slice()[..keep].to_vec()))
    }

    /// Select the constituent [`Tree`] referenced by this pointer inside `tree`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn select(&self, tree: &Tree<String, String>) -> Result<Tree<String, String>> {
        match self {
            Self::Tree { .. } => {
                let pos = self.treepos(tree)?;
                let node = tree.get_position(&pos).ok_or_else(|| {
                    NltkError::domain(
                        "corpus",
                        format!("tree position `{pos:?}` not found in parse tree"),
                    )
                })?;
                match node {
                    nltk_resf_core::tree::TreeNodeRef::Node(sub) => Ok(sub.clone()),
                    nltk_resf_core::tree::TreeNodeRef::Leaf(leaf) => Ok(Tree::new(
                        leaf.clone(),
                        Vec::<TreeNode<String, String>>::new(),
                    )),
                }
            }
            Self::Split(pieces) => {
                let mut children = Vec::with_capacity(pieces.len());
                for p in pieces {
                    children.push(TreeNode::Node(p.select(tree)?));
                }
                Ok(Tree::new("*SPLIT*".to_owned(), children))
            }
            Self::Chain(pieces) => {
                let mut children = Vec::with_capacity(pieces.len());
                for p in pieces {
                    children.push(TreeNode::Node(p.select(tree)?));
                }
                Ok(Tree::new("*CHAIN*".to_owned(), children))
            }
        }
    }
}

impl PartialOrd for PropbankPointer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PropbankPointer {
    fn cmp(&self, other: &Self) -> Ordering {
        let (w1, h1) = self.lead_key();
        let (w2, h2) = other.lead_key();
        w1.cmp(&w2).then_with(|| h2.cmp(&h1))
    }
}

impl fmt::Display for PropbankPointer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tree { wordnum, height } => write!(f, "{wordnum}:{height}"),
            Self::Split(pieces) => {
                for (i, p) in pieces.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{p}")?;
                }
                Ok(())
            }
            Self::Chain(pieces) => {
                for (i, p) in pieces.iter().enumerate() {
                    if i > 0 {
                        f.write_str("*")?;
                    }
                    write!(f, "{p}")?;
                }
                Ok(())
            }
        }
    }
}

/// 5-character PropBank verbal inflection code (`form`, `tense`, `aspect`, `person`, `voice`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PropbankInflection {
    /// Inflection form (`i`, `g`, `p`, `v`, `-`).
    pub form: char,
    /// Inflection tense (`f`, `p`, `n`, `-`).
    pub tense: char,
    /// Inflection aspect (`p`, `o`, `b`, `-`).
    pub aspect: char,
    /// Inflection person (`3`, `-`).
    pub person: char,
    /// Inflection voice (`a`, `p`, `-`).
    pub voice: char,
}

impl PropbankInflection {
    /// Parse and strictly validate a 5-character PropBank inflection string (for example `"vp--a"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn parse(raw: &str) -> Result<Self> {
        let chars: Vec<char> = raw.chars().collect();
        if chars.len() != 5 {
            return Err(NltkError::domain(
                "corpus",
                format!("bad propbank inflection string `{raw}`"),
            ));
        }
        let valid = matches!(chars[0], 'i' | 'g' | 'p' | 'v' | '-')
            && matches!(chars[1], 'f' | 'p' | 'n' | '-')
            && matches!(chars[2], 'p' | 'o' | 'b' | '-')
            && matches!(chars[3], '3' | '-')
            && matches!(chars[4], 'a' | 'p' | '-');
        if !valid {
            return Err(NltkError::domain(
                "corpus",
                format!("bad propbank inflection string `{raw}`"),
            ));
        }
        Ok(Self {
            form: chars[0],
            tense: chars[1],
            aspect: chars[2],
            person: chars[3],
            voice: chars[4],
        })
    }
}

impl fmt::Display for PropbankInflection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}{}{}{}",
            self.form, self.tense, self.aspect, self.person, self.voice
        )
    }
}

/// Single predicate-argument annotation instance from PropBank (`prop.txt`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropbankInstance {
    /// Treebank file ID (after optional `parse_fileid_xform`).
    pub fileid: String,
    /// 0-based sentence index within `fileid`.
    pub sentnum: usize,
    /// 0-based word index of the predicate within the sentence.
    pub wordnum: usize,
    /// Annotator tagger identifier (for example `"gold"`).
    pub tagger: String,
    /// Roleset ID (for example `"rise.01"`).
    pub roleset: String,
    /// Verbal inflection metadata.
    pub inflection: PropbankInflection,
    /// Tree pointer locating the predicate (`-rel`).
    pub predicate: PropbankPointer,
    /// Argument list `(pointer, label)` (for example `(0:2, "ARG1")`).
    pub arguments: Vec<(PropbankPointer, String)>,
}

impl PropbankInstance {
    /// Parse a single PropBank annotation line strictly (CWE-248 malformed-line validation).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse(line: &str, strip_wsj: bool) -> Result<Self> {
        let pieces: Vec<&str> = line.split_whitespace().collect();
        if pieces.len() < 7 {
            return Err(NltkError::domain(
                "corpus",
                format!("badly formatted propbank line `{line}`"),
            ));
        }
        let raw_fileid = pieces[0];
        let fileid = if strip_wsj {
            strip_wsj_prefix(raw_fileid)
        } else {
            raw_fileid.to_owned()
        };
        let sentnum = pieces[1].parse::<usize>().map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted propbank line `{line}`"))
        })?;
        let wordnum = pieces[2].parse::<usize>().map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted propbank line `{line}`"))
        })?;
        let tagger = pieces[3].to_owned();
        let roleset = pieces[4].to_owned();
        let inflection = PropbankInflection::parse(pieces[5]).map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted propbank line `{line}`"))
        })?;

        let mut rel_token: Option<&str> = None;
        let mut raw_args = Vec::new();
        for &tok in &pieces[6..] {
            if tok.ends_with("-rel") {
                if rel_token.is_some() {
                    return Err(NltkError::domain(
                        "corpus",
                        format!("badly formatted propbank line `{line}`"),
                    ));
                }
                rel_token = Some(tok);
            } else {
                raw_args.push(tok);
            }
        }
        let Some(rel_str) = rel_token else {
            return Err(NltkError::domain(
                "corpus",
                format!("badly formatted propbank line `{line}`"),
            ));
        };
        let pred_loc = &rel_str[..rel_str.len() - "-rel".len()];
        let predicate = PropbankPointer::parse(pred_loc).map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted propbank line `{line}`"))
        })?;

        let mut arguments = Vec::with_capacity(raw_args.len());
        for arg in raw_args {
            let Some((argloc, argid)) = arg.split_once('-') else {
                return Err(NltkError::domain(
                    "corpus",
                    format!("badly formatted propbank line `{line}`"),
                ));
            };
            let ptr = PropbankPointer::parse(argloc).map_err(|_| {
                NltkError::domain("corpus", format!("badly formatted propbank line `{line}`"))
            })?;
            arguments.push((ptr, argid.to_owned()));
        }

        Ok(Self {
            fileid,
            sentnum,
            wordnum,
            tagger,
            roleset,
            inflection,
            predicate,
            arguments,
        })
    }

    /// Return the predicate baseform (prefix before `'.'` in `roleset`).
    pub fn baseform(&self) -> &str {
        self.roleset.split('.').next().unwrap_or(&self.roleset)
    }

    /// Return the predicate sense number (segment after `'.'` in `roleset`).
    pub fn sensenumber(&self) -> Option<&str> {
        self.roleset.split('.').nth(1)
    }

    /// Resolve this instance's parse tree from an explicitly injected [`BracketParseCorpusReader`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn tree(
        &self,
        parse_corpus: &BracketParseCorpusReader,
    ) -> Result<Option<Tree<String, String>>> {
        if !parse_corpus.fileids().iter().any(|f| f == &self.fileid) {
            return Ok(None);
        }
        let sents = parse_corpus.parsed_sents(Some(&[self.fileid.as_str()]))?;
        Ok(sents.into_iter().nth(self.sentnum))
    }
}

/// Argument role entry inside a [`PropbankRoleset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropbankRole {
    /// Role number or modifier code (for example `"0"`, `"1"`, `"m"`).
    pub n: String,
    /// Optional function tag (`f` attribute, for example `"LOC"`).
    pub f: Option<String>,
    /// Human-readable role description (`descr` attribute).
    pub descr: String,
}

/// Parsed `<roleset>` element from a PropBank (or NomBank) frameset XML file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropbankRoleset {
    /// Roleset identifier (`id` attribute, for example `"turn.01"`).
    pub id: String,
    /// Optional human-readable name (`name` attribute).
    pub name: Option<String>,
    /// Argument roles declared under `roles/role`.
    pub roles: Vec<PropbankRole>,
    /// Raw parsed XML element for full inspection.
    pub xml: XmlElement,
}

/// Parse all `<roleset>` elements from a frameset XML root element.
pub(crate) fn extract_rolesets_from_xml(root: &XmlElement) -> Vec<PropbankRoleset> {
    let mut out = Vec::new();
    for rs in root.find_all("predicate/roleset") {
        let id = rs.attr("id").unwrap_or("").to_owned();
        let name = rs.attr("name").map(str::to_owned);
        let roles = rs
            .find_all("roles/role")
            .into_iter()
            .map(|r| PropbankRole {
                n: r.attr("n").unwrap_or("").to_owned(),
                f: r.attr("f").map(str::to_owned),
                descr: r.attr("descr").unwrap_or("").to_owned(),
            })
            .collect();
        out.push(PropbankRoleset {
            id,
            name,
            roles,
            xml: rs.clone(),
        });
    }
    out
}

// DD:DQ-88 — Implement PropBankCorpusReader with stateless injected parse_corpus and opt-in external DOCTYPE XML parsing.
/// Thread-safe, stateless-global-free reader for the PropBank corpus.
#[derive(Debug, Clone)]
pub struct PropBankCorpusReader {
    base: CorpusBase,
    propfile: String,
    framefiles: BTreeSet<String>,
    verbsfile: Option<String>,
    strip_wsj: bool,
    parse_corpus: Option<BracketParseCorpusReader>,
}

impl PropBankCorpusReader {
    /// Construct a [`PropBankCorpusReader`] with default options.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(
        root: CorpusRoot,
        propfile: impl Into<String>,
        framefiles: FileIdSpec,
        verbsfile: Option<String>,
    ) -> Result<Self> {
        Self::with_options(
            root,
            propfile,
            framefiles,
            verbsfile,
            true,
            CorpusEncoding::Utf8,
            CorpusLimits::default(),
        )
    }

    /// Construct a [`PropBankCorpusReader`] with explicit `strip_wsj`, encoding, and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        propfile: impl Into<String>,
        framefiles: FileIdSpec,
        verbsfile: Option<String>,
        strip_wsj: bool,
        encoding: CorpusEncoding,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, framefiles, encoding.into(), limits)?;
        let frame_set: BTreeSet<String> = base.fileids().iter().cloned().collect();
        Ok(Self {
            base,
            propfile: propfile.into(),
            framefiles: frame_set,
            verbsfile,
            strip_wsj,
            parse_corpus: None,
        })
    }

    /// Attach a [`BracketParseCorpusReader`] (such as Treebank) for resolving instance parse trees.
    pub fn with_parse_corpus(mut self, parse_corpus: BracketParseCorpusReader) -> Self {
        self.parse_corpus = Some(parse_corpus);
        self
    }

    /// Borrow the attached parse corpus, if any.
    pub fn parse_corpus(&self) -> Option<&BracketParseCorpusReader> {
        self.parse_corpus.as_ref()
    }

    fn read_root_text(&self, fileid: &str) -> Result<String> {
        let bytes = self.base.root().read_bytes(fileid, self.base.limits())?;
        self.base.encoding(fileid).decode_bytes(&bytes)
    }

    /// Return all non-empty lines from the PropBank annotation file (`prop.txt`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lines(&self) -> Result<Vec<String>> {
        let text = self.read_root_text(&self.propfile)?;
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }

    /// Parse all [`PropbankInstance`] records, optionally filtered by `baseform`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn instances(&self, baseform: Option<&str>) -> Result<Vec<PropbankInstance>> {
        let text = self.read_root_text(&self.propfile)?;
        let mut out = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let inst = PropbankInstance::parse(trimmed, self.strip_wsj)?;
            if let Some(bf) = baseform
                && inst.baseform() != bf
            {
                continue;
            }
            out.push(inst);
        }
        Ok(out)
    }

    /// Resolve the parse tree for `instance` using the attached `parse_corpus`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn tree_for(&self, instance: &PropbankInstance) -> Result<Option<Tree<String, String>>> {
        let Some(ref pc) = self.parse_corpus else {
            return Ok(None);
        };
        instance.tree(pc)
    }

    /// Return all verb lemmas listed in `verbs.txt`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn verbs(&self) -> Result<Vec<String>> {
        let Some(ref vf) = self.verbsfile else {
            return Err(NltkError::domain(
                "corpus",
                "verbs file is not configured on this PropBankCorpusReader",
            ));
        };
        let text = self.read_root_text(vf)?;
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }

    /// Look up a specific [`PropbankRoleset`] by ID (for example `"turn.01"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn roleset(&self, roleset_id: &str) -> Result<PropbankRoleset> {
        let baseform = roleset_id.split('.').next().unwrap_or(roleset_id);
        let framefile = format!("frames/{baseform}.xml");
        if !self.framefiles.contains(&framefile) {
            return Err(NltkError::domain(
                "corpus",
                format!("frameset file for `{roleset_id}` not found"),
            ));
        }
        let xml = self.parse_frame_xml(&framefile)?;
        for rs in extract_rolesets_from_xml(&xml) {
            if rs.id == roleset_id {
                return Ok(rs);
            }
        }
        Err(NltkError::domain(
            "corpus",
            format!("roleset `{roleset_id}` not found in `{framefile}`"),
        ))
    }

    /// Return all [`PropbankRoleset`] entries for `baseform` (or across all frameset files when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn rolesets(&self, baseform: Option<&str>) -> Result<Vec<PropbankRoleset>> {
        let targets: Vec<String> = if let Some(bf) = baseform {
            let ff = format!("frames/{bf}.xml");
            if !self.framefiles.contains(&ff) {
                return Err(NltkError::domain(
                    "corpus",
                    format!("frameset file for `{bf}` not found"),
                ));
            }
            vec![ff]
        } else {
            self.framefiles.iter().cloned().collect()
        };

        let mut out = Vec::new();
        for ff in targets {
            let xml = self.parse_frame_xml(&ff)?;
            out.extend(extract_rolesets_from_xml(&xml));
        }
        Ok(out)
    }

    fn parse_frame_xml(&self, framefile: &str) -> Result<XmlElement> {
        let raw = self.base.read_file_text(framefile)?;
        let cfg = self.base.limits().xml_parse_config_with_external_doctype();
        parse_xml_with_config(&raw, &cfg)
    }
}

impl CorpusReader for PropBankCorpusReader {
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
