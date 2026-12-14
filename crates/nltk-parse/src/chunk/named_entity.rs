//! Maximum-Entropy Named Entity Chunker (`NEChunkParser`, `NEChunkParserTagger`,
//! `MaxentNeChunker`) and stateless 3-tier `ne_chunk` / `ne_chunk_sents` entry points.
//!
//! Uses only NLTK 3.9+ non-pickle `maxent_ne_chunker_tab` parameter files (`weights.txt`,
//! `mapping.tab`, `labels.txt`, `alwayson.tab`); legacy `.pickle` models are rejected.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_corpus::loaders::words_with_finder;
use nltk_resf_infra::data::{ArchiveLimits, DataFinder, PathPointer};
use nltk_resf_infra::pathsec::{SafePath, SafeRoot};
use nltk_resf_infra::tabdata::{decode_lines, decode_table};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};
use nltk_resf_nlp::classify::{
    BinaryMaxentFeatureEncoding, ClassifierI, FeatureSet, FeatureValue, MaxentClassifier,
    MaxentDecoder, MaxentFeatureEncoding, MaxentTabFiles, MaxentTrainConfig, save_maxent_params,
};
use nltk_resf_nlp::limits::NlpLimits;
use nltk_resf_nlp::tag::{TaggedToken, TaggerI, str2tuple};

use crate::chunk::api::{ChunkNode, ChunkParserI, ChunkTree};
use crate::chunk::util::DEFAULT_CHUNK_ROOT_LABEL;
use crate::limits::ParseLimits;

/// Resource directory for the binary (`NE` vs `O`) Maxent NE chunker tab model.
pub const BINARY_NE_RESOURCE_DIR: &str = "chunkers/maxent_ne_chunker_tab/english_ace_binary/";

/// Resource directory for the multiclass (`PERSON`, `ORGANIZATION`, `GPE`, ...) Maxent NE model.
pub const MULTICLASS_NE_RESOURCE_DIR: &str =
    "chunkers/maxent_ne_chunker_tab/english_ace_multiclass/";

/// File ID inside `corpora/words` containing the 850-word English basic vocabulary.
pub const WORDS_EN_BASIC_RESOURCE: &str = "en-basic";

const FILE_WEIGHTS: &str = "weights.txt";
const FILE_MAPPING: &str = "mapping.tab";
const FILE_LABELS: &str = "labels.txt";
const FILE_ALWAYSON: &str = "alwayson.tab";

fn chunk_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("chunk", msg)
}

// DD:DQ-124 — Match upstream NEChunkParser shape() feature normalization deterministically.
/// Classify `word` into one of NLTK's orthographic shape categories (`"number"`, `"punct"`,
/// `"upcase"`, `"downcase"`, `"mixedcase"`, or `"other"`).
pub fn shape(word: &str) -> &'static str {
    if is_number_shape(word) {
        "number"
    } else if !word.is_empty() && word.chars().all(|c| !(c.is_alphanumeric() || c == '_')) {
        "punct"
    } else if !word.is_empty() && word.chars().all(|c| c.is_alphanumeric() || c == '_') {
        if is_python_title(word) {
            "upcase"
        } else if is_python_lower(word) {
            "downcase"
        } else {
            "mixedcase"
        }
    } else {
        "other"
    }
}

/// Match Python `re.match(r"[0-9]+(\.[0-9]*)?|[0-9]*\.[0-9]+$", word)`.
fn is_number_shape(word: &str) -> bool {
    let bytes = word.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    // Branch 1: starts with `[0-9]+` (unanchored at end, matching Python `re.match` without `$`).
    if bytes[0].is_ascii_digit() {
        return true;
    }
    // Branch 2: `[0-9]*\.[0-9]+$` with zero leading digits -> `\.[0-9]+$`
    bytes[0] == b'.' && bytes.len() > 1 && bytes[1..].iter().all(u8::is_ascii_digit)
}

fn is_python_title(word: &str) -> bool {
    let mut prev_cased = false;
    let mut has_cased = false;
    for ch in word.chars() {
        let is_upper = ch.is_uppercase();
        let is_lower = ch.is_lowercase();
        let is_cased = is_upper || is_lower;
        if is_cased {
            has_cased = true;
            if prev_cased {
                if !is_lower {
                    return false;
                }
            } else if !is_upper {
                return false;
            }
        }
        prev_cased = is_cased;
    }
    has_cased
}

fn is_python_lower(word: &str) -> bool {
    let mut has_cased = false;
    for ch in word.chars() {
        if ch.is_uppercase() {
            return false;
        }
        if ch.is_lowercase() {
            has_cased = true;
        }
    }
    has_cased
}

// DD:DQ-124 — Match upstream simplify_pos() helper (`V*` -> `"V"`, otherwise prefix before `'-'`).
/// Normalize a Penn Treebank POS tag for NE feature extraction (`"VBD"` -> `"V"`,
/// `"NNP-SBJ"` -> `"NNP"`).
pub fn simplify_pos(pos: &str) -> String {
    if pos.starts_with('V') {
        "V".to_owned()
    } else {
        pos.split('-').next().unwrap_or(pos).to_owned()
    }
}

fn prefix_chars_lower(s: &str, n: usize) -> String {
    s.chars().take(n).collect::<String>().to_lowercase()
}

fn suffix_chars_lower(s: &str, n: usize) -> String {
    let total = s.chars().count();
    let skip = total.saturating_sub(n);
    s.chars().skip(skip).collect::<String>().to_lowercase()
}

fn extract_ne_features(
    tokens: &[(String, String)],
    index: usize,
    history: &[String],
    english_wordlist: &BTreeSet<String>,
) -> FeatureSet {
    let word = tokens[index].0.as_str();
    let pos = simplify_pos(&tokens[index].1);

    let (prevword, prevpos, prevtag, prevshape): (
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    ) = if index == 0 {
        (None, None, None, None)
    } else if index == 1 {
        let pw = tokens[index - 1].0.to_lowercase();
        let pp = simplify_pos(&tokens[index - 1].1);
        // Upstream parity: at index 1, Python uses `history[0][0]` (single leading char)
        // and leaves `prevshape = None`.
        let pt = history
            .get(index - 1)
            .and_then(|h| h.chars().next())
            .map(|c| c.to_string());
        (Some(pw), Some(pp), pt, None)
    } else {
        let pw = tokens[index - 1].0.to_lowercase();
        let pp = simplify_pos(&tokens[index - 1].1);
        let pt = history.get(index - 1).cloned();
        let ps = shape(&pw).to_owned();
        (Some(pw), Some(pp), pt, Some(ps))
    };

    let (nextword, nextpos): (Option<String>, Option<String>) = if index + 1 >= tokens.len() {
        (None, None)
    } else {
        (
            Some(tokens[index + 1].0.to_lowercase()),
            Some(tokens[index + 1].1.to_lowercase()),
        )
    };

    let mut features = FeatureSet::new();
    features.insert("bias".to_owned(), FeatureValue::Bool(true));
    features.insert(
        "shape".to_owned(),
        FeatureValue::String(shape(word).to_owned()),
    );
    features.insert(
        "wordlen".to_owned(),
        FeatureValue::Int(word.chars().count() as i64),
    );
    features.insert(
        "prefix3".to_owned(),
        FeatureValue::String(prefix_chars_lower(word, 3)),
    );
    features.insert(
        "suffix3".to_owned(),
        FeatureValue::String(suffix_chars_lower(word, 3)),
    );
    features.insert("pos".to_owned(), FeatureValue::String(pos.clone()));
    features.insert("word".to_owned(), FeatureValue::String(word.to_owned()));
    features.insert(
        "en-wordlist".to_owned(),
        FeatureValue::Bool(english_wordlist.contains(word)),
    );
    features.insert("prevtag".to_owned(), opt_str_to_feature(prevtag.as_deref()));
    features.insert("prevpos".to_owned(), opt_str_to_feature(prevpos.as_deref()));
    features.insert("nextpos".to_owned(), opt_str_to_feature(nextpos.as_deref()));
    features.insert(
        "prevword".to_owned(),
        opt_str_to_feature(prevword.as_deref()),
    );
    features.insert(
        "nextword".to_owned(),
        opt_str_to_feature(nextword.as_deref()),
    );
    features.insert(
        "word+nextpos".to_owned(),
        FeatureValue::String(format!(
            "{}+{}",
            word.to_lowercase(),
            nextpos.as_deref().unwrap_or("None")
        )),
    );
    features.insert(
        "pos+prevtag".to_owned(),
        FeatureValue::String(format!("{pos}+{}", prevtag.as_deref().unwrap_or("None"))),
    );
    features.insert(
        "shape+prevtag".to_owned(),
        FeatureValue::String(format!(
            "{}+{}",
            prevshape.as_deref().unwrap_or("None"),
            prevtag.as_deref().unwrap_or("None")
        )),
    );

    features
}

fn opt_str_to_feature(opt: Option<&str>) -> FeatureValue {
    match opt {
        Some(s) => FeatureValue::String(s.to_owned()),
        None => FeatureValue::None,
    }
}

// DD:DQ-124 — Sequential Maxent IOB tagger consuming layer-4 MaxentClassifier and implementing TaggerI.
/// Sequential Maximum-Entropy IOB tagger backing [`NEChunkParser`].
///
/// The primary entry point is [`Self::tag_pos`], which takes `(word, pos)` pairs directly.
/// It also implements [`TaggerI`] by splitting `"word/POS"` strings via [`str2tuple`].
#[derive(Debug, Clone)]
pub struct NEChunkParserTagger {
    classifier: MaxentClassifier<String>,
    binary_encoding: Option<Arc<BinaryMaxentFeatureEncoding<String>>>,
    english_wordlist: BTreeSet<String>,
    limits: ParseLimits,
}

impl NEChunkParserTagger {
    /// Wrap an existing [`MaxentClassifier<String>`] into an [`NEChunkParserTagger`].
    pub fn from_classifier(classifier: MaxentClassifier<String>) -> Self {
        Self {
            classifier,
            binary_encoding: None,
            english_wordlist: BTreeSet::new(),
            limits: ParseLimits::default(),
        }
    }

    fn from_classifier_and_encoding(
        classifier: MaxentClassifier<String>,
        binary_encoding: Option<Arc<BinaryMaxentFeatureEncoding<String>>>,
        english_wordlist: BTreeSet<String>,
        limits: ParseLimits,
    ) -> Self {
        Self {
            classifier,
            binary_encoding,
            english_wordlist,
            limits,
        }
    }

    /// Train an [`NEChunkParserTagger`] from IOB-labeled POS-tagged sentences.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train(
        train_sents: &[Vec<((String, String), String)>],
        config: &MaxentTrainConfig,
        english_wordlist: BTreeSet<String>,
    ) -> Result<Self> {
        let mut train_toks: Vec<(FeatureSet, String)> = Vec::new();
        for sent in train_sents {
            let pos_tokens: Vec<(String, String)> = sent.iter().map(|(wp, _)| wp.clone()).collect();
            let mut history: Vec<String> = Vec::with_capacity(sent.len());
            for (idx, (_, iob_tag)) in sent.iter().enumerate() {
                let feats = extract_ne_features(&pos_tokens, idx, &history, &english_wordlist);
                train_toks.push((feats, iob_tag.clone()));
                history.push(iob_tag.clone());
            }
        }
        if train_toks.is_empty() {
            return Err(NltkError::invalid_argument(
                "train_sents",
                "NEChunkParserTagger::train requires at least one tagged token",
            ));
        }

        let base_enc = Arc::new(BinaryMaxentFeatureEncoding::train(
            &train_toks,
            config.count_cutoff,
            None,
            config.unseen_features,
            config.alwayson_features,
            &config.limits,
        )?);
        let dyn_enc: Arc<dyn MaxentFeatureEncoding<String>> = base_enc.clone();
        let classifier = MaxentClassifier::train_with_encoding(&train_toks, dyn_enc, config)?;

        Ok(Self {
            classifier,
            binary_encoding: Some(base_enc),
            english_wordlist,
            limits: ParseLimits::default(),
        })
    }

    /// Replace the `en-basic` English wordlist used for the `"en-wordlist"` feature.
    pub fn with_english_wordlist(mut self, wordlist: BTreeSet<String>) -> Self {
        self.english_wordlist = wordlist;
        self
    }

    /// Configure [`ParseLimits`] enforced during tagging.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(mut self, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Borrow the underlying [`MaxentClassifier<String>`].
    pub fn classifier(&self) -> &MaxentClassifier<String> {
        &self.classifier
    }

    /// Borrow the configured English wordlist.
    pub fn english_wordlist(&self) -> &BTreeSet<String> {
        &self.english_wordlist
    }

    /// Compute the 16-feature dictionary for token `index` given prior IOB `history`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn feature_detector(
        &self,
        tokens: &[(String, String)],
        index: usize,
        history: &[String],
    ) -> Result<FeatureSet> {
        if index >= tokens.len() {
            return Err(NltkError::invalid_argument(
                "index",
                format!(
                    "token index ({index}) out of bounds for sentence length {}",
                    tokens.len()
                ),
            ));
        }
        Ok(extract_ne_features(
            tokens,
            index,
            history,
            &self.english_wordlist,
        ))
    }

    /// Assign an IOB named-entity tag to every `(word, pos)` token in `tokens`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn tag_pos(&self, tokens: &[(String, String)]) -> Result<Vec<((String, String), String)>> {
        self.limits.check_token_count(tokens.len())?;
        let mut history: Vec<String> = Vec::with_capacity(tokens.len());
        let mut out: Vec<((String, String), String)> = Vec::with_capacity(tokens.len());

        for idx in 0..tokens.len() {
            let feats = extract_ne_features(tokens, idx, &history, &self.english_wordlist);
            let tag = self.classifier.classify(&feats)?;
            history.push(tag.clone());
            out.push((tokens[idx].clone(), tag));
        }

        Ok(out)
    }
}

impl TaggerI for NEChunkParserTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        self.limits.check_token_count(tokens.len())?;
        let pos_tokens: Vec<(String, String)> = tokens
            .iter()
            .map(|&raw| {
                let (word, pos_opt) = str2tuple(raw, "/");
                (word, pos_opt.unwrap_or_default())
            })
            .collect();
        let tagged = self.tag_pos(&pos_tokens)?;
        Ok(tokens
            .iter()
            .zip(tagged)
            .map(|(&orig, (_, ne_tag))| (orig.to_owned(), Some(ne_tag)))
            .collect())
    }
}

// DD:DQ-124 — Stateless, Send + Sync NEChunkParser loading non-pickle maxent_ne_chunker_tab models.
// DD:rej:pickle-deserialization — Reject .pickle NE chunker models; load only 4-file tab models.
/// Maximum-Entropy Named Entity Chunker implementing [`ChunkParserI`].
#[derive(Debug, Clone)]
pub struct NEChunkParser {
    tagger: NEChunkParserTagger,
    limits: ParseLimits,
}

/// Alias for [`NEChunkParser`] matching upstream `nltk.chunk.named_entity.Maxent_NE_Chunker`.
pub type MaxentNeChunker = NEChunkParser;

impl NEChunkParser {
    /// Construct an [`NEChunkParser`] from an existing [`NEChunkParserTagger`].
    pub fn from_tagger(tagger: NEChunkParserTagger) -> Self {
        let limits = tagger.limits;
        Self { tagger, limits }
    }

    /// Construct an [`NEChunkParser`] from in-memory 4-file Maxent `tab` artifacts.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn from_maxent_files(files: &MaxentTabFiles) -> Result<Self> {
        Self::from_maxent_files_with_limits(files, &NlpLimits::default(), ParseLimits::default())
    }

    /// Construct an [`NEChunkParser`] from [`MaxentTabFiles`] under explicit [`NlpLimits`] and
    /// [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn from_maxent_files_with_limits(
        files: &MaxentTabFiles,
        nlp_limits: &NlpLimits,
        parse_limits: ParseLimits,
    ) -> Result<Self> {
        parse_limits.validate()?;
        let (classifier, binary_encoding) = decode_maxent_with_encoding(files, nlp_limits)?;
        let tagger = NEChunkParserTagger::from_classifier_and_encoding(
            classifier,
            Some(binary_encoding),
            BTreeSet::new(),
            parse_limits,
        );
        Ok(Self {
            tagger,
            limits: parse_limits,
        })
    }

    /// Load a pretrained `maxent_ne_chunker_tab` model (`english_ace_binary` when `binary == true`,
    /// otherwise `english_ace_multiclass`) through `finder`.
    ///
    /// Optionally loads `corpora/words` (`en-basic`, 850 words) from the same `finder`, falling
    /// back cleanly to an empty wordlist when `corpora/words` is not installed.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Io`], or [`NltkError::Domain`] if input validation, security/resource limits,
    /// or processing constraints fail.
    pub fn load(finder: &DataFinder, binary: bool) -> Result<Self> {
        Self::load_with_limits(
            finder,
            binary,
            &NlpLimits::default(),
            ParseLimits::default(),
        )
    }

    /// Load a pretrained `maxent_ne_chunker_tab` model through `finder` with explicit limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Io`], or [`NltkError::Domain`] if input validation, security/resource limits,
    /// or processing constraints fail.
    pub fn load_with_limits(
        finder: &DataFinder,
        binary: bool,
        nlp_limits: &NlpLimits,
        parse_limits: ParseLimits,
    ) -> Result<Self> {
        parse_limits.validate()?;
        let resource_dir = if binary {
            BINARY_NE_RESOURCE_DIR
        } else {
            MULTICLASS_NE_RESOURCE_DIR
        };
        let tab_files = read_maxent_tab_files_from_finder(finder, resource_dir)?;
        let mut parser = Self::from_maxent_files_with_limits(&tab_files, nlp_limits, parse_limits)?;
        let wordlist = try_load_english_wordlist(finder);
        parser.tagger = parser.tagger.with_english_wordlist(wordlist);
        Ok(parser)
    }

    /// Load a pretrained `maxent_ne_chunker_tab` model using [`DataFinder::from_env`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Io`] if input validation, security/resource limits, or processing constraints
    /// fail.
    pub fn from_env(binary: bool) -> Result<Self> {
        Self::load(&DataFinder::from_env(), binary)
    }

    /// Train a new [`NEChunkParser`] from gold-standard named-entity [`ChunkTree`]s.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn train(train_trees: &[ChunkTree]) -> Result<Self> {
        Self::train_with_config(train_trees, &MaxentTrainConfig::default(), BTreeSet::new())
    }

    /// Train a new [`NEChunkParser`] with explicit [`MaxentTrainConfig`] and English wordlist.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train_with_config(
        train_trees: &[ChunkTree],
        config: &MaxentTrainConfig,
        english_wordlist: BTreeSet<String>,
    ) -> Result<Self> {
        if train_trees.is_empty() {
            return Err(NltkError::invalid_argument(
                "train_trees",
                "NEChunkParser::train requires at least one training chunk tree",
            ));
        }
        let mut corpus: Vec<Vec<((String, String), String)>> =
            Vec::with_capacity(train_trees.len());
        for tree in train_trees {
            corpus.push(parse_to_tagged(tree)?);
        }
        let tagger = NEChunkParserTagger::train(&corpus, config, english_wordlist)?;
        Ok(Self {
            tagger,
            limits: ParseLimits::default(),
        })
    }

    /// Explicitly inject the `en-basic` English wordlist used by the feature detector.
    pub fn with_english_wordlist(mut self, wordlist: BTreeSet<String>) -> Self {
        self.tagger = self.tagger.with_english_wordlist(wordlist);
        self
    }

    /// Override [`ParseLimits`] enforced during parsing.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(mut self, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        self.tagger = self.tagger.with_limits(limits)?;
        self.limits = limits;
        Ok(self)
    }

    /// Borrow the underlying [`NEChunkParserTagger`].
    pub fn tagger(&self) -> &NEChunkParserTagger {
        &self.tagger
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Save the Maxent model parameters as 4 LF-only UTF-8 `tab` files strictly inside `root`/`rel_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn save_params(&self, root: &SafeRoot, rel_dir: impl AsRef<Path>) -> Result<SafePath> {
        let Some(ref enc) = self.tagger.binary_encoding else {
            return Err(chunk_err(
                "NEChunkParser cannot save parameters: classifier was not built with a BinaryMaxentFeatureEncoding",
            ));
        };
        let weights = self.tagger.classifier.weights();
        if weights.len() != enc.length() {
            return Err(chunk_err(
                "NEChunkParser cannot save parameters whose weight vector carries an extra GIS correction feature; train with MaxentAlgorithm::Iis",
            ));
        }
        save_maxent_params(root, rel_dir, weights, enc.as_ref())
    }
}

impl ChunkParserI for NEChunkParser {
    fn parse(&self, tokens: &[(String, String)]) -> Result<ChunkTree> {
        self.limits.check_token_count(tokens.len())?;
        let tagged = self.tagger.tag_pos(tokens)?;
        Ok(tagged_to_parse(&tagged))
    }
}

fn tagged_to_parse(tagged_tokens: &[((String, String), String)]) -> ChunkTree {
    let mut children: Vec<ChunkNode> = Vec::new();
    for (tok, tag) in tagged_tokens {
        if tag == "O" {
            children.push(TreeNode::Leaf(tok.clone()));
        } else if let Some(cat) = tag.strip_prefix("B-") {
            children.push(TreeNode::Node(Tree::new(
                cat.to_owned(),
                vec![TreeNode::Leaf(tok.clone())],
            )));
        } else if let Some(cat) = tag.strip_prefix("I-") {
            let can_append = match children.last() {
                Some(TreeNode::Node(prev)) => prev.label() == cat,
                _ => false,
            };
            if can_append {
                if let Some(TreeNode::Node(prev)) = children.last_mut() {
                    prev.push(TreeNode::Leaf(tok.clone()));
                }
            } else {
                children.push(TreeNode::Node(Tree::new(
                    cat.to_owned(),
                    vec![TreeNode::Leaf(tok.clone())],
                )));
            }
        } else {
            children.push(TreeNode::Leaf(tok.clone()));
        }
    }
    Tree::new(DEFAULT_CHUNK_ROOT_LABEL.to_owned(), children)
}

fn parse_to_tagged(tree: &ChunkTree) -> Result<Vec<((String, String), String)>> {
    let mut out = Vec::new();
    for child in tree.children() {
        match child {
            TreeNode::Node(sub) => {
                let mut first = true;
                for leaf_node in sub.children() {
                    match leaf_node {
                        TreeNode::Leaf(wp) => {
                            let tag = if first {
                                first = false;
                                format!("B-{}", sub.label())
                            } else {
                                format!("I-{}", sub.label())
                            };
                            out.push((wp.clone(), tag));
                        }
                        TreeNode::Node(_) => {
                            return Err(chunk_err(
                                "NEChunkParser training trees must be shallow (chunk depth <= 1)",
                            ));
                        }
                    }
                }
            }
            TreeNode::Leaf(wp) => {
                out.push((wp.clone(), "O".to_owned()));
            }
        }
    }
    Ok(out)
}

fn try_load_english_wordlist(finder: &DataFinder) -> BTreeSet<String> {
    let Ok(reader) = words_with_finder(finder) else {
        return BTreeSet::new();
    };
    let Ok(list) = reader.words(Some(&[WORDS_EN_BASIC_RESOURCE])) else {
        return BTreeSet::new();
    };
    list.into_iter().collect()
}

fn read_maxent_tab_files_from_finder(
    finder: &DataFinder,
    resource_dir: &str,
) -> Result<MaxentTabFiles> {
    let trimmed = resource_dir.trim_end_matches('/');
    let dir_ptr = match finder.find(resource_dir) {
        Ok(ptr) => ptr,
        Err(_) => finder.find(&format!("{trimmed}/"))?,
    };
    let archive_limits = finder.archive_limits();
    let weights = read_tab_member(&dir_ptr, FILE_WEIGHTS, archive_limits)?;
    let mapping = read_tab_member(&dir_ptr, FILE_MAPPING, archive_limits)?;
    let labels = read_tab_member(&dir_ptr, FILE_LABELS, archive_limits)?;
    let alwayson = read_tab_member(&dir_ptr, FILE_ALWAYSON, archive_limits)?;
    MaxentTabFiles::from_utf8_bytes(&weights, &mapping, &labels, &alwayson)
}

fn read_tab_member(
    dir_ptr: &PathPointer,
    file_name: &str,
    archive_limits: &ArchiveLimits,
) -> Result<Vec<u8>> {
    match dir_ptr {
        PathPointer::FileSystem(fs_ptr) => {
            let root = SafeRoot::new(fs_ptr.path())?;
            let safe_file = root.resolve(file_name)?;
            let meta = fs::symlink_metadata(safe_file.as_path()).map_err(|err| {
                NltkError::io(format!("inspecting NE model file `{file_name}`"), err)
            })?;
            if meta.file_type().is_symlink() {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::SymlinkEscape,
                    format!("refusing symbolic link NE model file `{file_name}`"),
                ));
            }
            if !meta.is_file() {
                return Err(NltkError::invalid_argument(
                    "file_name",
                    format!("NE model entry `{file_name}` is not a regular file"),
                ));
            }
            fs::read(safe_file.as_path())
                .map_err(|err| NltkError::io(format!("reading NE model file `{file_name}`"), err))
        }
        PathPointer::Zip(zip_ptr) => {
            let child = zip_ptr.join(file_name)?;
            child.read_bytes(archive_limits)
        }
        _ => Err(chunk_err(
            "unsupported PathPointer variant for NE chunker model file",
        )),
    }
}

fn decode_maxent_with_encoding(
    files: &MaxentTabFiles,
    limits: &NlpLimits,
) -> Result<(
    MaxentClassifier<String>,
    Arc<BinaryMaxentFeatureEncoding<String>>,
)> {
    // Delegate full validation (finiteness, bounds, contiguous fids) to MaxentDecoder first.
    let classifier = MaxentDecoder::decode_tab_files(files, limits)?;
    let labels = decode_lines(&files.labels_txt)?;
    let mapping = MaxentDecoder::decode_mapping(&files.mapping_tab, limits.max_features)?;
    let alwayson_rows = decode_table(&files.alwayson_tab)?;
    let mut alwayson = BTreeMap::new();
    for row in alwayson_rows {
        if row.len() == 2
            && let Ok(fid) = row[1].parse::<usize>()
        {
            alwayson.insert(row[0].clone(), fid);
        }
    }
    let encoding = Arc::new(BinaryMaxentFeatureEncoding::from_explicit_parts(
        labels,
        mapping,
        alwayson,
        BTreeMap::new(),
    )?);
    Ok((classifier, encoding))
}

// DD:DQ-124 — Tier 1 stateless ne_chunk reusing a caller-owned NEChunkParser (zero global cache).
/// Chunk named entities in a single POS-tagged sentence using a caller-owned [`NEChunkParser`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn ne_chunk_with(
    chunker: &NEChunkParser,
    tagged_tokens: &[(String, String)],
) -> Result<ChunkTree> {
    chunker.parse(tagged_tokens)
}

// DD:DQ-124 — Tier 1 stateless ne_chunk_sents reusing a caller-owned NEChunkParser.
/// Chunk named entities across multiple POS-tagged sentences using a caller-owned [`NEChunkParser`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn ne_chunk_sents_with(
    chunker: &NEChunkParser,
    tagged_sents: &[&[(String, String)]],
) -> Result<Vec<ChunkTree>> {
    chunker.parse_sents(tagged_sents)
}

// DD:DQ-124 — Tier 2 stateless ne_chunk loading NEChunkParser via an injected DataFinder.
/// Chunk named entities in a single POS-tagged sentence by loading `maxent_ne_chunker_tab` via
/// `finder` (`binary = true` yields `"NE"` labels; `binary = false` yields multiclass ACE labels).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or [`NltkError::Io`]
/// if input validation, security/resource limits, or processing constraints fail.
pub fn ne_chunk_with_finder(
    finder: &DataFinder,
    tagged_tokens: &[(String, String)],
    binary: bool,
) -> Result<ChunkTree> {
    let chunker = NEChunkParser::load(finder, binary)?;
    ne_chunk_with(&chunker, tagged_tokens)
}

// DD:DQ-124 — Tier 2 stateless ne_chunk_sents sharing one DataFinder load across all sentences.
/// Chunk named entities across multiple POS-tagged sentences, loading `maxent_ne_chunker_tab` once
/// through `finder`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or [`NltkError::Io`]
/// if input validation, security/resource limits, or processing constraints fail.
pub fn ne_chunk_sents_with_finder(
    finder: &DataFinder,
    tagged_sents: &[&[(String, String)]],
    binary: bool,
) -> Result<Vec<ChunkTree>> {
    let chunker = NEChunkParser::load(finder, binary)?;
    ne_chunk_sents_with(&chunker, tagged_sents)
}

// DD:F-1 — Preserve Python NLTK top-level ne_chunk convenience entry point without global cache.
// DD:DQ-124 — Tier 3 convenience ne_chunk backed by DataFinder::from_env().
/// Chunk named entities in a single POS-tagged sentence using [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or [`NltkError::Io`]
/// if input validation, security/resource limits, or processing constraints fail.
pub fn ne_chunk(tagged_tokens: &[(String, String)], binary: bool) -> Result<ChunkTree> {
    ne_chunk_with_finder(&DataFinder::from_env(), tagged_tokens, binary)
}

// DD:F-1 — Preserve Python NLTK top-level ne_chunk_sents convenience entry point without global cache.
// DD:DQ-124 — Tier 3 convenience ne_chunk_sents backed by DataFinder::from_env().
/// Chunk named entities across multiple POS-tagged sentences using [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or [`NltkError::Io`]
/// if input validation, security/resource limits, or processing constraints fail.
pub fn ne_chunk_sents(
    tagged_sents: &[&[(String, String)]],
    binary: bool,
) -> Result<Vec<ChunkTree>> {
    ne_chunk_sents_with_finder(&DataFinder::from_env(), tagged_sents, binary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nltk_resf_nlp::classify::MaxentAlgorithm;

    #[test]
    fn shape_and_simplify_pos_match_upstream() {
        assert_eq!(shape("123"), "number");
        assert_eq!(shape("3.14"), "number");
        assert_eq!(shape(".5"), "number");
        assert_eq!(shape("1990s"), "number");
        assert_eq!(shape("."), "punct");
        assert_eq!(shape("---"), "punct");
        assert_eq!(shape("New"), "upcase");
        assert_eq!(shape("york"), "downcase");
        assert_eq!(shape("IBM"), "mixedcase");
        assert_eq!(shape("McDonald"), "mixedcase");
        assert_eq!(shape("co-op"), "other");

        assert_eq!(simplify_pos("VBD"), "V");
        assert_eq!(simplify_pos("VBZ"), "V");
        assert_eq!(simplify_pos("NNP-SBJ"), "NNP");
        assert_eq!(simplify_pos("DT"), "DT");
    }

    #[test]
    fn train_parse_tagger_bridge_and_save_reload_roundtrip() {
        let s1 = Tree::new(
            "S".to_owned(),
            vec![
                TreeNode::Node(Tree::new(
                    "PERSON".to_owned(),
                    vec![
                        TreeNode::Leaf(("Alice".to_owned(), "NNP".to_owned())),
                        TreeNode::Leaf(("Smith".to_owned(), "NNP".to_owned())),
                    ],
                )),
                TreeNode::Leaf(("visited".to_owned(), "VBD".to_owned())),
                TreeNode::Node(Tree::new(
                    "GPE".to_owned(),
                    vec![TreeNode::Leaf(("Paris".to_owned(), "NNP".to_owned()))],
                )),
            ],
        );
        let s2 = Tree::new(
            "S".to_owned(),
            vec![
                TreeNode::Node(Tree::new(
                    "PERSON".to_owned(),
                    vec![TreeNode::Leaf(("Bob".to_owned(), "NNP".to_owned()))],
                )),
                TreeNode::Leaf(("visited".to_owned(), "VBD".to_owned())),
                TreeNode::Node(Tree::new(
                    "GPE".to_owned(),
                    vec![TreeNode::Leaf(("London".to_owned(), "NNP".to_owned()))],
                )),
            ],
        );

        let cfg = MaxentTrainConfig::default()
            .with_algorithm(MaxentAlgorithm::Iis)
            .with_max_iter(10);
        let wl: BTreeSet<String> = ["visited".to_owned()].into_iter().collect();
        let parser = NEChunkParser::train_with_config(&[s1.clone(), s2], &cfg, wl).unwrap();

        let query = vec![
            ("Alice".to_owned(), "NNP".to_owned()),
            ("Smith".to_owned(), "NNP".to_owned()),
            ("visited".to_owned(), "VBD".to_owned()),
            ("Paris".to_owned(), "NNP".to_owned()),
        ];
        let parsed = ne_chunk_with(&parser, &query).unwrap();
        assert_eq!(parsed, s1);

        // TaggerI bridge via "word/POS" splitting.
        let bridged = parser
            .tagger()
            .tag(&["Alice/NNP", "Smith/NNP", "visited/VBD", "Paris/NNP"])
            .unwrap();
        assert_eq!(bridged.len(), 4);
        assert_eq!(bridged[0].1.as_deref(), Some("B-PERSON"));
        assert_eq!(bridged[1].1.as_deref(), Some("I-PERSON"));
        assert_eq!(bridged[2].1.as_deref(), Some("O"));
        assert_eq!(bridged[3].1.as_deref(), Some("B-GPE"));

        // Save parameters into a temporary SafeRoot and reload via DataFinder.
        let tmp_base =
            std::env::temp_dir().join(format!("nltk_parse_ne_roundtrip_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_base);
        fs::create_dir_all(&tmp_base).unwrap();
        let root = SafeRoot::new(&tmp_base).unwrap();
        let saved = parser
            .save_params(
                &root,
                "chunkers/maxent_ne_chunker_tab/english_ace_multiclass",
            )
            .unwrap();
        assert!(saved.as_path().join("weights.txt").is_file());

        let finder = DataFinder::new(vec![tmp_base.clone()]);
        let reloaded = ne_chunk_with_finder(&finder, &query, false).unwrap();
        assert_eq!(reloaded, s1);

        let _ = fs::remove_dir_all(&tmp_base);
    }
}
