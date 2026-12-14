//! Kyoto University and NTT Blog Corpus reader (`KNBCorpusReader`).

use nltk_resf_core::dependency::DependencyGraph;
use nltk_resf_core::tree::Tree;
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::util::split_blankline_blocks;

/// Single morpheme `(surface, space_joined_annotations)` parsed from a KNP line.
pub type KnbMorph = (String, String);

/// Default bunsetsu label formatter matching upstream `knbc._morphs2str_default`.
pub fn default_knbc_morphs2str(morphs: &[KnbMorph]) -> String {
    morphs
        .iter()
        .filter(|(surf, _)| surf != "EOS")
        .map(|(surf, _)| surf.as_str())
        .collect::<Vec<&str>>()
        .join("/")
}

struct KnbBunsetsu {
    dep_parent: isize,
    rel: char,
    morphs: Vec<KnbMorph>,
}

fn parse_knp_bunsetsu(block: &str, fileid: &str) -> Result<Vec<KnbBunsetsu>> {
    let mut nodes: Vec<KnbBunsetsu> = Vec::new();
    for (line_idx, raw_line) in block.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line == "EOS" {
            continue;
        }
        if line.starts_with('*') || line.starts_with('+') {
            let mut parts = line.split_whitespace();
            let _marker = parts.next();
            let Some(dep_spec) = parts.next() else {
                return Err(NltkError::domain(
                    "corpus",
                    format!(
                        "malformed KNBC bunsetsu header in `{fileid}` line {}: missing dependency spec",
                        line_idx + 1
                    ),
                ));
            };
            let Some(rel_ch) = dep_spec.chars().last() else {
                return Err(NltkError::domain(
                    "corpus",
                    format!(
                        "malformed KNBC dependency spec `{dep_spec}` in `{fileid}` line {}",
                        line_idx + 1
                    ),
                ));
            };
            if !matches!(rel_ch, 'A' | 'D' | 'I' | 'P') {
                return Err(NltkError::domain(
                    "corpus",
                    format!(
                        "unsupported KNBC dependency relation `{rel_ch}` in `{fileid}` line {}",
                        line_idx + 1
                    ),
                ));
            }
            let num_part = &dep_spec[..dep_spec.len() - rel_ch.len_utf8()];
            let dep_parent = num_part.parse::<isize>().map_err(|_| {
                NltkError::domain(
                    "corpus",
                    format!(
                        "invalid KNBC head index `{num_part}` in `{fileid}` line {}",
                        line_idx + 1
                    ),
                )
            })?;
            nodes.push(KnbBunsetsu {
                dep_parent,
                rel: rel_ch,
                morphs: Vec::new(),
            });
        } else {
            let Some(last_node) = nodes.last_mut() else {
                return Err(NltkError::domain(
                    "corpus",
                    format!(
                        "KNBC morpheme line before any bunsetsu header in `{fileid}` line {}",
                        line_idx + 1
                    ),
                ));
            };
            let mut cells = line.split(' ');
            let surface = cells.next().unwrap_or("").to_owned();
            let rest = cells.collect::<Vec<&str>>().join(" ");
            last_node.morphs.push((surface, rest));
        }
    }
    Ok(nodes)
}

fn build_knb_dependency_graph<F>(
    bunsetsus: &[KnbBunsetsu],
    morphs2str: &F,
    base: &CorpusBase,
    fileid: &str,
) -> Result<DependencyGraph>
where
    F: Fn(&[KnbMorph]) -> String,
{
    if bunsetsus.is_empty() {
        return Err(NltkError::domain(
            "corpus",
            format!("empty KNBC dependency block in `{fileid}`"),
        ));
    }

    let mut root_rel: Option<String> = None;
    let mut conll_lines = Vec::with_capacity(bunsetsus.len());
    for (idx, b) in bunsetsus.iter().enumerate() {
        let raw_label = morphs2str(&b.morphs);
        let safe_label = raw_label.replace(['\t', '\r', '\n'], " ");
        let head_1based = if b.dep_parent == -1 {
            root_rel = Some(b.rel.to_string());
            0usize
        } else if b.dep_parent >= 0 && (b.dep_parent as usize) < bunsetsus.len() {
            (b.dep_parent as usize) + 1
        } else {
            return Err(NltkError::domain(
                "corpus",
                format!(
                    "KNBC head index {} out of range (len={}) at bunsetsu {idx} in `{fileid}`",
                    b.dep_parent,
                    bunsetsus.len()
                ),
            ));
        };
        conll_lines.push(format!("{safe_label}\tBUNSETSU\t{head_1based}\t{}", b.rel));
    }

    let conll_text = conll_lines.join("\n");
    let cfg = base
        .limits()
        .depgraph_config
        .clone()
        .with_cell_separator(Some("\t".to_owned()))
        .with_top_relation_label(root_rel.unwrap_or_else(|| "D".to_owned()));
    DependencyGraph::from_conll_with_config(&conll_text, &cfg).map_err(|err| {
        NltkError::domain(
            "corpus",
            format!("failed to build KNBC dependency graph in `{fileid}`: {err}"),
        )
    })
}

// DD:DQ-79 — Support KNBC KNP format returning both bunsetsu Trees and DependencyGraphs.
/// Reader for the Kyoto University and NTT Blog Corpus (`knbc`) in KNP annotation format.
#[derive(Debug, Clone)]
pub struct KNBCorpusReader {
    base: CorpusBase,
}

impl KNBCorpusReader {
    /// Construct a [`KNBCorpusReader`] with default UTF-8 encoding and limits.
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

    /// Construct a [`KNBCorpusReader`] with explicit encoding (such as [`CorpusEncoding::EucJp`])
    /// and [`CorpusLimits`].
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

    /// Return morpheme-tagged sentences `(surface, annotation_str)`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<KnbMorph>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut sents = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for block in split_blankline_blocks(&text, self.base.limits())? {
                let mut sent = Vec::new();
                for line in block.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty()
                        || trimmed.starts_with("EOS")
                        || trimmed.starts_with('*')
                        || trimmed.starts_with('#')
                        || trimmed.starts_with('+')
                    {
                        continue;
                    }
                    let mut cells = trimmed.split(' ');
                    let surf = cells.next().unwrap_or("").to_owned();
                    let rest = cells.collect::<Vec<&str>>().join(" ");
                    sent.push((surf, rest));
                }
                if !sent.is_empty() {
                    sents.push(sent);
                }
            }
        }
        Ok(sents)
    }

    /// Return flat morpheme-tagged words.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn tagged_words(&self, fileids: Option<&[&str]>) -> Result<Vec<KnbMorph>> {
        let mut out = Vec::new();
        for sent in self.tagged_sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return untagged sentences of morpheme surface forms.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        Ok(self
            .tagged_sents(fileids)?
            .into_iter()
            .map(|sent| sent.into_iter().map(|(w, _)| w).collect())
            .collect())
    }

    /// Return flat morpheme surface forms.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for sent in self.sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return parsed bunsetsu [`DependencyGraph`] objects using [`default_knbc_morphs2str`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn dependency_graphs(&self, fileids: Option<&[&str]>) -> Result<Vec<DependencyGraph>> {
        self.dependency_graphs_with(fileids, default_knbc_morphs2str)
    }

    /// Return parsed bunsetsu [`DependencyGraph`] objects using a custom `morphs2str` formatter.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn dependency_graphs_with<F>(
        &self,
        fileids: Option<&[&str]>,
        morphs2str: F,
    ) -> Result<Vec<DependencyGraph>>
    where
        F: Fn(&[KnbMorph]) -> String,
    {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut graphs = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for block in split_blankline_blocks(&text, self.base.limits())? {
                let bunsetsus = parse_knp_bunsetsu(&block, fid)?;
                if bunsetsus.is_empty() {
                    continue;
                }
                graphs.push(build_knb_dependency_graph(
                    &bunsetsus,
                    &morphs2str,
                    &self.base,
                    fid,
                )?);
            }
        }
        Ok(graphs)
    }

    /// Return parsed bunsetsu trees (`Tree<String, String>`) using [`default_knbc_morphs2str`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn parsed_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Tree<String, String>>> {
        self.parsed_sents_with(fileids, default_knbc_morphs2str)
    }

    /// Return parsed bunsetsu trees using a custom `morphs2str` formatter.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parsed_sents_with<F>(
        &self,
        fileids: Option<&[&str]>,
        morphs2str: F,
    ) -> Result<Vec<Tree<String, String>>>
    where
        F: Fn(&[KnbMorph]) -> String,
    {
        let graphs = self.dependency_graphs_with(fileids, morphs2str)?;
        let mut trees = Vec::with_capacity(graphs.len());
        for graph in graphs {
            let tree = graph.to_tree().map_err(|err| {
                NltkError::domain("corpus", format!("failed to build KNBC tree: {err}"))
            })?;
            trees.push(tree);
        }
        Ok(trees)
    }
}

impl CorpusReader for KNBCorpusReader {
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
