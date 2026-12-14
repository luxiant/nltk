//! NomBank nominal predicate-argument corpus reader (`NomBankCorpusReader`, `NombankInstance`).

use std::collections::BTreeSet;

use nltk_resf_core::tree::Tree;
use nltk_resf_infra::xml::{XmlElement, parse_xml_with_config};
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::bracket_parse::BracketParseCorpusReader;
use crate::reader::propbank::{
    PropbankPointer, PropbankRoleset, extract_rolesets_from_xml, strip_wsj_prefix,
};

/// Single nominal predicate-argument annotation instance from `nombank.1.0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NombankInstance {
    /// Treebank file ID (after optional WSJ prefix stripping).
    pub fileid: String,
    /// 0-based sentence index within `fileid`.
    pub sentnum: usize,
    /// 0-based word index of the nominal predicate.
    pub wordnum: usize,
    /// Baseform of the nominal predicate (for example `"%"` or `"rise"`).
    pub baseform: String,
    /// Sense number string (for example `"01"`).
    pub sensenumber: String,
    /// Tree pointer locating the predicate (`-rel`).
    pub predicate: PropbankPointer,
    /// Predicate identifier label (for example `"rel"`).
    pub predid: String,
    /// Argument list `(pointer, label)`.
    pub arguments: Vec<(PropbankPointer, String)>,
}

impl NombankInstance {
    /// Parse a single NomBank annotation line strictly (CWE-248 malformed-line validation).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse(line: &str, strip_wsj: bool) -> Result<Self> {
        let pieces: Vec<&str> = line.split_whitespace().collect();
        if pieces.len() < 6 {
            return Err(NltkError::domain(
                "corpus",
                format!("badly formatted nombank line `{line}`"),
            ));
        }
        let fileid = if strip_wsj {
            strip_wsj_prefix(pieces[0])
        } else {
            pieces[0].to_owned()
        };
        let sentnum = pieces[1].parse::<usize>().map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted nombank line `{line}`"))
        })?;
        let wordnum = pieces[2].parse::<usize>().map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted nombank line `{line}`"))
        })?;
        let baseform = pieces[3].to_owned();
        let sensenumber = pieces[4].to_owned();

        let mut rel_token: Option<&str> = None;
        let mut raw_args = Vec::new();
        for &tok in &pieces[5..] {
            if tok.contains("-rel") {
                if rel_token.is_some() {
                    return Err(NltkError::domain(
                        "corpus",
                        format!("badly formatted nombank line `{line}`"),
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
                format!("badly formatted nombank line `{line}`"),
            ));
        };
        let Some((predloc, predid)) = rel_str.split_once('-') else {
            return Err(NltkError::domain(
                "corpus",
                format!("badly formatted nombank line `{line}`"),
            ));
        };
        let predicate = PropbankPointer::parse(predloc).map_err(|_| {
            NltkError::domain("corpus", format!("badly formatted nombank line `{line}`"))
        })?;

        let mut arguments = Vec::with_capacity(raw_args.len());
        for arg in raw_args {
            let Some((argloc, argid)) = arg.split_once('-') else {
                return Err(NltkError::domain(
                    "corpus",
                    format!("badly formatted nombank line `{line}`"),
                ));
            };
            let ptr = PropbankPointer::parse(argloc).map_err(|_| {
                NltkError::domain("corpus", format!("badly formatted nombank line `{line}`"))
            })?;
            arguments.push((ptr, argid.to_owned()));
        }

        Ok(Self {
            fileid,
            sentnum,
            wordnum,
            baseform,
            sensenumber,
            predicate,
            predid: predid.to_owned(),
            arguments,
        })
    }

    /// Return the normalized NomBank roleset identifier (mapping `%` -> `perc-sign` and
    /// `1/10` / `1-slash-10` -> `oneslashonezero`).
    pub fn roleset(&self) -> String {
        let mapped = self
            .baseform
            .replace('%', "perc-sign")
            .replace("1/10", "1-slash-10")
            .replace("1-slash-10", "oneslashonezero");
        format!("{mapped}.{}", self.sensenumber)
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

// DD:DQ-89 — Include NomBankCorpusReader with perc-sign/oneslashonezero mapping, CWE-248 checks, and opt-in external DOCTYPE XML parsing.
/// Thread-safe, stateless-global-free reader for the NomBank 1.0 corpus.
#[derive(Debug, Clone)]
pub struct NomBankCorpusReader {
    base: CorpusBase,
    nomfile: String,
    framefiles: BTreeSet<String>,
    nounsfile: Option<String>,
    strip_wsj: bool,
    parse_corpus: Option<BracketParseCorpusReader>,
}

impl NomBankCorpusReader {
    /// Construct a [`NomBankCorpusReader`] with default options.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(
        root: CorpusRoot,
        nomfile: impl Into<String>,
        framefiles: FileIdSpec,
        nounsfile: Option<String>,
    ) -> Result<Self> {
        Self::with_options(
            root,
            nomfile,
            framefiles,
            nounsfile,
            true,
            CorpusEncoding::Utf8,
            CorpusLimits::default(),
        )
    }

    /// Construct a [`NomBankCorpusReader`] with explicit `strip_wsj`, encoding, and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        nomfile: impl Into<String>,
        framefiles: FileIdSpec,
        nounsfile: Option<String>,
        strip_wsj: bool,
        encoding: CorpusEncoding,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, framefiles, encoding.into(), limits)?;
        let frame_set: BTreeSet<String> = base.fileids().iter().cloned().collect();
        Ok(Self {
            base,
            nomfile: nomfile.into(),
            framefiles: frame_set,
            nounsfile,
            strip_wsj,
            parse_corpus: None,
        })
    }

    /// Attach a [`BracketParseCorpusReader`] for resolving instance parse trees.
    pub fn with_parse_corpus(mut self, parse_corpus: BracketParseCorpusReader) -> Self {
        self.parse_corpus = Some(parse_corpus);
        self
    }

    fn read_root_text(&self, fileid: &str) -> Result<String> {
        let bytes = self.base.root().read_bytes(fileid, self.base.limits())?;
        self.base.encoding(fileid).decode_bytes(&bytes)
    }

    /// Return all non-empty lines from the NomBank annotation file.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn lines(&self) -> Result<Vec<String>> {
        let text = self.read_root_text(&self.nomfile)?;
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }

    /// Parse all [`NombankInstance`] records, optionally filtered by `baseform`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn instances(&self, baseform: Option<&str>) -> Result<Vec<NombankInstance>> {
        let text = self.read_root_text(&self.nomfile)?;
        let mut out = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let inst = NombankInstance::parse(trimmed, self.strip_wsj)?;
            if let Some(bf) = baseform
                && inst.baseform != bf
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
    pub fn tree_for(&self, instance: &NombankInstance) -> Result<Option<Tree<String, String>>> {
        let Some(ref pc) = self.parse_corpus else {
            return Ok(None);
        };
        instance.tree(pc)
    }

    /// Return all noun lemmas listed in `nombank.1.0.words`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn nouns(&self) -> Result<Vec<String>> {
        let Some(ref nf) = self.nounsfile else {
            return Err(NltkError::domain(
                "corpus",
                "nouns file is not configured on this NomBankCorpusReader",
            ));
        };
        let text = self.read_root_text(nf)?;
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }

    /// Look up a specific [`PropbankRoleset`] by ID (for example `"perc-sign.01"` or `"rise.01"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn roleset(&self, roleset_id: &str) -> Result<PropbankRoleset> {
        let raw_base = roleset_id.split('.').next().unwrap_or(roleset_id);
        let mapped_base = raw_base
            .replace("perc-sign", "%")
            .replace("oneslashonezero", "1/10")
            .replace("1/10", "1-slash-10");
        let framefile = format!("frames/{mapped_base}.xml");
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

impl CorpusReader for NomBankCorpusReader {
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
