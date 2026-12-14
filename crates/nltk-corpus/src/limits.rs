//! Resource ceilings and parser configurations for safe corpus loading.
//!
//! Centralizes file count, file byte size, line length, XML size/depth, archive extraction,
//! and WordNet traversal bounds in [`CorpusLimits`] and [`WordNetLimits`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_corpus::limits::{CorpusLimits, WordNetLimits};
//!
//! let limits = CorpusLimits::new().with_max_files(500).with_max_file_bytes(1024 * 1024);
//! assert_eq!(limits.max_files, 500);
//!
//! let wn = WordNetLimits::default();
//! assert!(wn.max_closure_depth > 0);
//! ```

use nltk_resf_core::dependency::ConllParseConfig;
use nltk_resf_core::tree::TreeParseConfig;
use nltk_resf_infra::data::ArchiveLimits;
use nltk_resf_infra::redos::RedosLimits;
use nltk_resf_infra::xml::{DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH, XmlParseConfig};

// DD:DQ-73 — Define explicit default resource ceilings for corpus readers.
/// Default maximum single corpus file size in bytes (64 MiB).
pub const DEFAULT_CORPUS_MAX_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum number of files enumerated for a single corpus root.
pub const DEFAULT_CORPUS_MAX_FILES: usize = 20_000;

/// Default maximum single line length in bytes when streaming corpus text (1 MiB).
pub const DEFAULT_CORPUS_MAX_LINE_BYTES: usize = 1024 * 1024;

/// Default maximum XML corpus document size in bytes (8 MiB).
pub const DEFAULT_CORPUS_MAX_XML_BYTES: usize = DEFAULT_MAX_XML_BYTES;

/// Default maximum XML element nesting depth for XML corpora.
pub const DEFAULT_CORPUS_MAX_XML_DEPTH: usize = DEFAULT_MAX_XML_DEPTH;

// DD:DQ-83 — Define explicit default graph traversal and morphology ceilings for WordNet.
/// Default maximum relation closure / hypernym walk depth for WordNet graph traversals.
pub const DEFAULT_MAX_WORDNET_CLOSURE_DEPTH: usize = 256;

/// Default maximum number of hypernym paths enumerated for a single WordNet synset.
pub const DEFAULT_MAX_WORDNET_PATHS: usize = 10_000;

/// Default maximum input word length (in Unicode scalar values) accepted by WordNet `morphy`.
pub const DEFAULT_MAX_MORPHY_WORD_LEN: usize = 256;

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-83 — Bound WordNet graph depth, path explosion, and morphology input length.
/// Safety limits governing WordNet graph traversals and morphological analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordNetLimits {
    /// Maximum depth allowed for recursive or iterative hypernym/relation graph walks.
    pub max_closure_depth: usize,
    /// Maximum number of paths produced by `hypernym_paths` before aborting with a domain error.
    pub max_paths: usize,
    /// Maximum word length (in characters) accepted by `morphy`.
    pub max_morphy_word_len: usize,
}

impl Default for WordNetLimits {
    fn default() -> Self {
        Self {
            max_closure_depth: DEFAULT_MAX_WORDNET_CLOSURE_DEPTH,
            max_paths: DEFAULT_MAX_WORDNET_PATHS,
            max_morphy_word_len: DEFAULT_MAX_MORPHY_WORD_LEN,
        }
    }
}

impl WordNetLimits {
    /// Construct [`WordNetLimits`] with default safety bounds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the maximum WordNet relation traversal depth.
    pub fn with_max_closure_depth(mut self, max_closure_depth: usize) -> Self {
        self.max_closure_depth = max_closure_depth;
        self
    }

    /// Override the maximum number of enumerated hypernym paths.
    pub fn with_max_paths(mut self, max_paths: usize) -> Self {
        self.max_paths = max_paths;
        self
    }

    /// Override the maximum input word length accepted by `morphy`.
    pub fn with_max_morphy_word_len(mut self, max_morphy_word_len: usize) -> Self {
        self.max_morphy_word_len = max_morphy_word_len;
        self
    }
}

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-73 — Centralize all file, archive, regex, XML, tree, and dependency ceilings in CorpusLimits.
/// Unified resource limits applied by corpus roots and readers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusLimits {
    /// Maximum byte length allowed for any single corpus file read.
    pub max_file_bytes: usize,
    /// Maximum number of files enumerated under a single corpus root.
    pub max_files: usize,
    /// Maximum byte length allowed for a single line during block reading.
    pub max_line_bytes: usize,
    /// Maximum byte length allowed for a single XML corpus document.
    pub max_xml_bytes: usize,
    /// Maximum element nesting depth allowed for XML corpus documents.
    pub max_xml_depth: usize,
    /// ZIP archive safety limits (defaults to `max_entries = 20_000` for large corpora such as Reuters).
    pub archive_limits: ArchiveLimits,
    /// Regular expression safety limits for file ID and category matching.
    pub redos_limits: RedosLimits,
    /// Tree parser safety limits for bracket-parse corpora.
    pub tree_config: TreeParseConfig,
    /// CoNLL dependency parser safety limits for dependency corpora.
    pub depgraph_config: ConllParseConfig,
    /// Graph traversal and morphology limits for WordNet readers.
    pub wordnet_limits: WordNetLimits,
}

impl Default for CorpusLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: DEFAULT_CORPUS_MAX_FILE_BYTES,
            max_files: DEFAULT_CORPUS_MAX_FILES,
            max_line_bytes: DEFAULT_CORPUS_MAX_LINE_BYTES,
            max_xml_bytes: DEFAULT_CORPUS_MAX_XML_BYTES,
            max_xml_depth: DEFAULT_CORPUS_MAX_XML_DEPTH,
            archive_limits: ArchiveLimits::default().with_max_entries(DEFAULT_CORPUS_MAX_FILES),
            redos_limits: RedosLimits::default(),
            tree_config: TreeParseConfig::default().with_remove_empty_top_bracketing(true),
            depgraph_config: ConllParseConfig::default(),
            wordnet_limits: WordNetLimits::default(),
        }
    }
}

impl CorpusLimits {
    /// Construct [`CorpusLimits`] with default safety bounds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the maximum byte size for a single corpus file.
    pub fn with_max_file_bytes(mut self, max_file_bytes: usize) -> Self {
        self.max_file_bytes = max_file_bytes;
        self
    }

    /// Override the maximum number of files enumerated under a corpus root.
    pub fn with_max_files(mut self, max_files: usize) -> Self {
        self.max_files = max_files;
        self
    }

    /// Override the maximum byte length for a single text line.
    pub fn with_max_line_bytes(mut self, max_line_bytes: usize) -> Self {
        self.max_line_bytes = max_line_bytes;
        self
    }

    /// Override the maximum XML document byte size.
    pub fn with_max_xml_bytes(mut self, max_xml_bytes: usize) -> Self {
        self.max_xml_bytes = max_xml_bytes;
        self
    }

    /// Override the maximum XML element nesting depth.
    pub fn with_max_xml_depth(mut self, max_xml_depth: usize) -> Self {
        self.max_xml_depth = max_xml_depth;
        self
    }

    /// Override the ZIP [`ArchiveLimits`].
    pub fn with_archive_limits(mut self, archive_limits: ArchiveLimits) -> Self {
        self.archive_limits = archive_limits;
        self
    }

    /// Override the [`RedosLimits`] applied to compiled regex filters.
    pub fn with_redos_limits(mut self, redos_limits: RedosLimits) -> Self {
        self.redos_limits = redos_limits;
        self
    }

    /// Override the [`TreeParseConfig`] applied by bracket-parse readers.
    pub fn with_tree_config(mut self, tree_config: TreeParseConfig) -> Self {
        self.tree_config = tree_config;
        self
    }

    /// Override the [`ConllParseConfig`] applied by dependency readers.
    pub fn with_depgraph_config(mut self, depgraph_config: ConllParseConfig) -> Self {
        self.depgraph_config = depgraph_config;
        self
    }

    /// Override the [`WordNetLimits`] applied by WordNet readers.
    pub fn with_wordnet_limits(mut self, wordnet_limits: WordNetLimits) -> Self {
        self.wordnet_limits = wordnet_limits;
        self
    }

    /// Derive an [`XmlParseConfig`] from `max_xml_bytes` and `max_xml_depth`.
    pub fn xml_parse_config(&self) -> XmlParseConfig {
        XmlParseConfig::new()
            .with_max_bytes(self.max_xml_bytes)
            .with_max_depth(self.max_xml_depth)
    }

    /// Derive an [`XmlParseConfig`] opting in to subset-free external DOCTYPE headers
    /// for PropBank, VerbNet, and NomBank XML files.
    pub fn xml_parse_config_with_external_doctype(&self) -> XmlParseConfig {
        self.xml_parse_config().with_allow_external_doctype(true)
    }
}
