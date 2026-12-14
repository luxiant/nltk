//! SemCor semantically tagged XML corpus reader (`SemcorCorpusReader`, `SemcorTagMode`).

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::Result;
use nltk_resf_infra::xml::{XmlElement, parse_xml_with_config};

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::wordnet::{WordNetCorpusReader, WordNetPos};

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-89 — Select POS, semantic, or combined chunk tagging in SemcorCorpusReader.
/// Tagging mode for [`SemcorCorpusReader::tagged_chunks`] and [`SemcorCorpusReader::tagged_sents`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SemcorTagMode {
    /// Emit part-of-speech trees only (`Tree(pos, words)`).
    Pos,
    /// Emit semantic sense / named-entity trees only (`Tree(sense, words)`).
    Sem,
    /// Emit semantic trees wrapping POS trees (`Tree(sense, [Tree(pos, words)])`).
    Both,
}

// DD:DQ-89 — Include SemcorCorpusReader with strict safe XML parsing and optional injected WordNet sense resolution.
/// Thread-safe, stateless-global-free reader for the SemCor XML corpus.
#[derive(Debug, Clone)]
pub struct SemcorCorpusReader {
    base: CorpusBase,
    wordnet: Option<WordNetCorpusReader>,
}

impl SemcorCorpusReader {
    /// Construct a [`SemcorCorpusReader`] with default UTF-8 encoding and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, CorpusLimits::default())
    }

    /// Construct a [`SemcorCorpusReader`] with explicit [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, CorpusEncoding::Utf8.into(), limits)?;
        Ok(Self {
            base,
            wordnet: None,
        })
    }

    /// Attach a [`WordNetCorpusReader`] to resolve `lemma%lexsn` keys into canonical WordNet lemma labels.
    pub fn with_wordnet(mut self, wordnet: WordNetCorpusReader) -> Self {
        self.wordnet = Some(wordnet);
        self
    }

    /// Parse a single SemCor XML file under strict XXE-free settings (`allow_external_doctype = false`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn xml(&self, fileid: &str) -> Result<XmlElement> {
        let raw = self.base.read_file_text(fileid)?;
        let cfg = self.base.limits().xml_parse_config();
        parse_xml_with_config(&raw, &cfg)
    }

    /// Return all words and punctuation symbols (splitting multiword `_` units into tokens).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for sent in self.sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return all sentences as lists of words.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        let target_files = self.base.resolve_fileids(fileids)?;
        let mut out = Vec::new();
        for fid in target_files {
            let root = self.xml(&fid)?;
            for s_el in collect_sentences(&root) {
                let mut sent = Vec::new();
                for w_el in collect_xml_words(s_el) {
                    sent.extend(split_semcor_words(&w_el.text_content()));
                }
                out.push(sent);
            }
        }
        Ok(out)
    }

    /// Return all multiword chunks across the selected files.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn chunks(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        let mut out = Vec::new();
        for sent in self.chunk_sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return sentences as lists of multiword chunks (`Vec<String>`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn chunk_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<String>>>> {
        let target_files = self.base.resolve_fileids(fileids)?;
        let mut out = Vec::new();
        for fid in target_files {
            let root = self.xml(&fid)?;
            for s_el in collect_sentences(&root) {
                let mut sent = Vec::new();
                for w_el in collect_xml_words(s_el) {
                    sent.push(split_semcor_words(&w_el.text_content()));
                }
                out.push(sent);
            }
        }
        Ok(out)
    }

    /// Return tagged chunks across the selected files as [`Tree<String, String>`] nodes.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn tagged_chunks(
        &self,
        fileids: Option<&[&str]>,
        mode: SemcorTagMode,
    ) -> Result<Vec<Tree<String, String>>> {
        let mut out = Vec::new();
        for sent in self.tagged_sents(fileids, mode)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return sentences of tagged chunks as [`Tree<String, String>`] nodes.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn tagged_sents(
        &self,
        fileids: Option<&[&str]>,
        mode: SemcorTagMode,
    ) -> Result<Vec<Vec<Tree<String, String>>>> {
        let target_files = self.base.resolve_fileids(fileids)?;
        let pos_tag = !matches!(mode, SemcorTagMode::Sem);
        let sem_tag = !matches!(mode, SemcorTagMode::Pos);
        let mut out = Vec::new();
        for fid in target_files {
            let root = self.xml(&fid)?;
            for s_el in collect_sentences(&root) {
                let mut sent = Vec::new();
                for w_el in collect_xml_words(s_el) {
                    sent.push(build_tagged_chunk(
                        w_el,
                        pos_tag,
                        sem_tag,
                        self.wordnet.as_ref(),
                    ));
                }
                out.push(sent);
            }
        }
        Ok(out)
    }
}

impl CorpusReader for SemcorCorpusReader {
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

fn collect_sentences(root: &XmlElement) -> Vec<&XmlElement> {
    let mut out = Vec::new();
    let mut stack: Vec<&XmlElement> = vec![root];
    while let Some(el) = stack.pop() {
        if el.name == "s" {
            out.push(el);
        } else {
            let children: Vec<&XmlElement> = el.children_elements().collect();
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
    }
    out
}

fn collect_xml_words(sent_el: &XmlElement) -> Vec<&XmlElement> {
    let mut out = Vec::new();
    let mut stack: Vec<&XmlElement> = Vec::new();
    let children: Vec<&XmlElement> = sent_el.children_elements().collect();
    for child in children.into_iter().rev() {
        stack.push(child);
    }
    while let Some(el) = stack.pop() {
        if el.name == "wf" || el.name == "punc" {
            out.push(el);
        } else {
            let sub: Vec<&XmlElement> = el.children_elements().collect();
            for child in sub.into_iter().rev() {
                stack.push(child);
            }
        }
    }
    out
}

fn split_semcor_words(raw: &str) -> Vec<String> {
    raw.split('_').map(str::to_owned).collect()
}

fn build_tagged_chunk(
    xmlword: &XmlElement,
    pos_tag: bool,
    sem_tag: bool,
    wordnet: Option<&WordNetCorpusReader>,
) -> Tree<String, String> {
    let text = xmlword.text_content();
    let words = split_semcor_words(&text);
    let leaf_nodes: Vec<TreeNode<String, String>> = words.into_iter().map(TreeNode::Leaf).collect();

    let lemma = xmlword.attr("lemma").unwrap_or(&text);
    let lexsn = xmlword.attr("lexsn");
    let sensenum = xmlword.attr("wnsn");
    let is_oov_ne = xmlword.attr("pn").is_some();
    let pos_label = xmlword.attr("pos").unwrap_or("None").to_owned();

    let resolved_sense: Option<String> = if let Some(wnsn) = sensenum {
        let wnpos_str = lexsn
            .and_then(|ls| ls.split(':').next())
            .and_then(|p| p.parse::<u8>().ok())
            .and_then(|num| WordNetPos::from_pos_number(num).ok())
            .map(|p| p.as_str())
            .unwrap_or("n");
        let wn_resolved = if let (Some(wn), Some(ls)) = (wordnet, lexsn) {
            let sense_key = format!("{lemma}%{ls}");
            wn.lemma_from_key(&sense_key)
                .ok()
                .map(|lem| format!("{}.{}", lem.synset().name(), lem.name()))
        } else {
            None
        };
        Some(wn_resolved.unwrap_or_else(|| match wnsn.parse::<u32>() {
            Ok(num) => format!("{lemma}.{wnpos_str}.{num:02}"),
            Err(_) => format!("{lemma}.{wnpos_str}.{wnsn}"),
        }))
    } else {
        None
    };

    let bottom: Vec<TreeNode<String, String>> = if pos_tag {
        vec![TreeNode::Node(Tree::new(pos_label.clone(), leaf_nodes))]
    } else {
        leaf_nodes
    };

    if sem_tag && is_oov_ne {
        let ne_tree = Tree::new("NE".to_owned(), bottom);
        if let Some(sense) = resolved_sense {
            Tree::new(sense, vec![TreeNode::Node(ne_tree)])
        } else {
            ne_tree
        }
    } else if sem_tag && let Some(sense) = resolved_sense {
        Tree::new(sense, bottom)
    } else if pos_tag {
        if let Some(TreeNode::Node(t)) = bottom.into_iter().next() {
            t
        } else {
            Tree::new(pos_label, Vec::new())
        }
    } else {
        Tree::new("None".to_owned(), bottom)
    }
}
