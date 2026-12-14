//! Top-level facade crate for the Natural Language Toolkit in Rust.
//!
//! All re-exports are declared explicitly to prevent namespace shadowing while preserving
//! ergonomic NLTK top-level access.

// DD:F-3 — Deny unsafe code across the top-level facade crate.
// DD:DQ-158 — Publish the top-level facade crate under the nltk-resf namespace.
#![deny(unsafe_code)]

// DD:DQ-2 — Depend unidirectionally on layer-0 nltk-infra.
// DD:DQ-14 — Explicitly re-export unified error types at the crate root.
pub use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

// DD:F-1 — Preserve ergonomic top-level NLTK convenience functions without wildcard imports.
// DD:DQ-14 — Explicitly re-export primary sequence and n-gram helpers at the crate root.
// DD:DQ-39 — Explicitly re-export core-1 convenience domain types at the crate root.
// DD:DQ-48 — Explicitly re-export core-2 convenience grammar and feature-structure types at the crate root.
// DD:DQ-58 — Explicitly re-export 10 primary text-1 tokenizer types and helpers at the crate root.
// DD:DQ-68 — Explicitly re-export 22 primary text-2 stem, metrics, and collocations symbols at the crate root.
// DD:DQ-90 — Explicitly re-export WordNetLemmatizer at the crate root without wildcard imports.
// DD:DQ-100 — Explicitly re-export 12 primary nlp-1 classifier and clusterer types at the crate root.
// DD:DQ-110 — Explicitly re-export 22 primary nlp-2 tagger types and helpers at the crate root.
// DD:DQ-119 — Explicitly re-export 17 primary nlp-3 text, sentiment, wsd, and translate symbols at the crate root.
// DD:DQ-128 — Explicitly re-export 12 primary parse-1 chunk and parse convenience symbols at the crate root.
// DD:DQ-136 — Explicitly re-export 8 primary parse-2 feature, dependency, and CCG symbols at the crate root.
// DD:DQ-148 — Explicitly re-export 14 primary semantics-1 sem and inference symbols at the crate root.
// DD:DQ-154 — Conditionally expose top-level nltk::download and nltk::download_to behind the optional `http` feature.
// DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
pub use nltk_resf_core::dependency::DependencyGraph;
pub use nltk_resf_core::featstruct::{FeatDict, FeatList, FeatStruct};
pub use nltk_resf_core::grammar::{
    CFG, DependencyGrammar, FeatureGrammar, Nonterminal, PCFG, ProbabilisticProduction, Production,
    induce_pcfg,
};
pub use nltk_resf_core::probability::{ConditionalFreqDist, FreqDist};
pub use nltk_resf_core::tree::{ImmutableTree, ProbabilisticTree, Tree};
pub use nltk_resf_corpus::lemmatizer::WordNetLemmatizer;
pub use nltk_resf_infra::util::{
    bigrams, everygrams, ngrams, pad_sequence, pairwise, skipgrams, trigrams,
};
pub use nltk_resf_nlp::classify::{
    ClassifierI, ConditionalExponentialClassifier, DecisionTreeClassifier, MaxentClassifier,
    MultiClassifierI, NaiveBayesClassifier, PositiveNaiveBayesClassifier, TextCat,
};
pub use nltk_resf_nlp::cluster::{ClusterI, EMClusterer, GAAClusterer, KMeansClusterer};
pub use nltk_resf_nlp::sentiment::{SentimentAnalyzer, SentimentIntensityAnalyzer};
pub use nltk_resf_nlp::tag::{
    AffixTagger, BigramTagger, BrillTagger, BrillTaggerTrainer, ClassifierBasedPOSTagger,
    ClassifierBasedTagger, DefaultTagger, HiddenMarkovModelTagger, HiddenMarkovModelTrainer,
    NgramTagger, PerceptronTagger, RegexpTagger, TaggerI, TnT, TrigramTagger, UnigramTagger,
    map_tag, pos_tag, pos_tag_sents, str2tuple, tuple2str, untag,
};
pub use nltk_resf_nlp::text::{
    ConcordanceIndex, ContextIndex, Text, TextCollection, TokenSearcher,
};
pub use nltk_resf_nlp::translate::{
    AlignedSent, Alignment, IBMModel1, IBMModel2, IBMModel3, IBMModel4, IBMModel5, PhraseTable,
    StackDecoder,
};
pub use nltk_resf_nlp::wsd::lesk;
pub use nltk_resf_parse::ccg::{CCGChartParser, CCGLexicon};
pub use nltk_resf_parse::chunk::{
    ChunkParserI, ChunkScore, NEChunkParser, RegexpParser, ne_chunk, ne_chunk_sents,
};
pub use nltk_resf_parse::parse::{
    ChartParser, EarleyChartParser, FeatureChartParser, FeatureEarleyChartParser, FeatureParserI,
    NonprojectiveDependencyParser, ParserI, ProjectiveDependencyParser, RecursiveDescentParser,
    ShiftReduceParser, TransitionParser, ViterbiParser,
};
pub use nltk_resf_semantics::inference::{
    DiscourseTester, ModelBuilder, Prover, ResolutionProver, TableauProver,
};
pub use nltk_resf_semantics::sem::{
    Assignment, CooperStore, DRS, DrtExpression, DrtGlue, Glue, Model, Valuation, read_valuation,
};
pub use nltk_resf_text::collocations::{
    BigramCollocationFinder, QuadgramCollocationFinder, TrigramCollocationFinder,
};
pub use nltk_resf_text::metrics::{
    AnnotationTask, BigramAssocMeasures, ConfusionMatrix, QuadgramAssocMeasures,
    TrigramAssocMeasures, accuracy, edit_distance, f_measure, jaccard_distance, masi_distance, pk,
    precision, recall, windowdiff,
};
pub use nltk_resf_text::stem::{
    LancasterStemmer, PorterStemmer, RegexpStemmer, SnowballStemmer, StemmerI,
};
pub use nltk_resf_text::tokenize::{
    NLTKWordTokenizer, PunktSentenceTokenizer, RegexpTokenizer, TokenizerI, TreebankWordTokenizer,
    TweetTokenizer, WhitespaceTokenizer, WordPunctTokenizer, sent_tokenize, word_tokenize,
};

/// Lazy sequence combinators and deterministic insertion-ordered map.
pub mod collections {
    // DD:DQ-14 — Explicitly re-export layer-0 collection types.
    pub use nltk_resf_infra::collections::{
        LazyConcatenation, LazyEnumerate, LazyMap, LazySequence, LazySequenceIter, LazySubsequence,
        LazyZip, OrderedMap,
    };
}

/// Sequence, n-gram, combinatorics, and deterministic graph utilities.
pub mod util {
    // DD:DQ-14 — Explicitly re-export layer-0 pure utility functions and constants.
    pub use nltk_resf_infra::util::{
        MAX_EVERYGRAMS_DEFAULT_LEN, MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW, PadOptions, bigrams,
        bigrams_with_options, breadth_first, choose, everygrams, flatten, invert_dict,
        invert_graph, ngrams, ngrams_with_options, pad_sequence, pad_sequence_with, pairwise,
        skipgrams, transitive_closure, trigrams, trigrams_with_options, unique_list,
    };
}

/// Filesystem sandbox containment and archive member path validation.
pub mod pathsec {
    // DD:DQ-14 — Explicitly re-export layer-0 path security primitives.
    pub use nltk_resf_infra::pathsec::{SafePath, SafeRoot, validate_archive_member_path};
}

/// Resource-bounded regular expression wrapper preventing ReDoS and memory exhaustion.
pub mod redos {
    // DD:DQ-14 — Explicitly re-export layer-0 ReDoS protection types and default bounds.
    pub use nltk_resf_infra::redos::{
        BoundedRegex, DEFAULT_COMPILED_SIZE_LIMIT, DEFAULT_DFA_SIZE_LIMIT, DEFAULT_MAX_INPUT_LEN,
        DEFAULT_MAX_PATTERN_LEN, RedosLimits,
    };
}

/// Whitelist-based tagged JSON serialization isolated from external JSON crate types.
pub mod jsontags {
    // DD:DQ-25 — Explicitly re-export layer-0 jsontags surface on the nltk facade.
    pub use nltk_resf_infra::jsontags::{
        DEFAULT_MAX_JSON_DEPTH, JsonTagCodec, JsonTagRegistry, JsonValue, TAG_PREFIX,
    };
}

/// Pure standard-library TSV (`tabdata`) encoding and decoding utilities.
pub mod tabdata {
    // DD:DQ-25 — Explicitly re-export layer-0 tabdata surface on the nltk facade.
    pub use nltk_resf_infra::tabdata::{
        decode_int_map, decode_lines, decode_row, decode_string_map, decode_string_set,
        decode_table, encode_int_map, encode_lines, encode_row, encode_string_map,
        encode_string_set, encode_table,
    };
}

/// Thread-safe NLTK resource locator, path pointers, and format decoder inversion boundary.
pub mod data {
    // DD:DQ-25 — Explicitly re-export layer-0 data loader types and archive limit bounds.
    pub use nltk_resf_infra::data::{
        ArchiveLimits, DEFAULT_MAX_ARCHIVE_ENTRIES, DEFAULT_MAX_ARCHIVE_ENTRY_BYTES,
        DEFAULT_MAX_ARCHIVE_TOTAL_BYTES, DEFAULT_MAX_COMPRESSION_RATIO, DataFinder,
        FileSystemPathPointer, MAX_ZIP_FALLBACK_DEPTH, PathPointer, ResourceDecoder,
        ResourceFormat, ZipFilePathPointer,
    };
}

/// Deterministic offline-safe NLTK data package downloader and index parser.
pub mod downloader {
    // DD:DQ-25 — Explicitly re-export layer-0 downloader surface without an offline top-level download stub.
    // DD:DQ-154 — Re-export synchronous HTTP transport types conditionally behind the optional `http` feature.
    pub use nltk_resf_infra::downloader::{
        Collection, DEFAULT_INDEX_URL, DEFAULT_MAX_DOWNLOAD_BYTES, DownloadConfig, DownloadIndex,
        Downloader, HttpTransport, InstallStatus, MemoryTransport, OfflineTransport, Package,
        default_download_dir, parse_index_xml,
    };
    #[cfg(feature = "http")]
    pub use nltk_resf_infra::downloader::{
        DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_REDIRECTS, DEFAULT_READ_TIMEOUT, DEFAULT_USER_AGENT,
        HttpClientTransport, HttpTransportConfig,
    };
}

// DD:F-1 — Restore Python NLTK top-level `nltk.download()` ergonomics behind the optional `http` feature.
// DD:DQ-154 — Delegate top-level download helpers statelessly to HttpClientTransport and Downloader.
/// Download an NLTK data package or collection into the default data directory.
///
/// Uses [`downloader::default_download_dir`] (creating the directory if absent),
/// [`downloader::DownloadConfig::default`], and [`downloader::HttpClientTransport::default`].
/// Already installed packages are skipped. Returns the list of target package IDs.
#[cfg(feature = "http")]
pub fn download(id_or_collection: &str) -> Result<Vec<String>> {
    let dir = downloader::default_download_dir()?;
    std::fs::create_dir_all(&dir).map_err(|err| {
        NltkError::io(
            format!(
                "creating default NLTK download directory `{}`",
                dir.display()
            ),
            err,
        )
    })?;
    let root = pathsec::SafeRoot::new(&dir)?;
    let config = downloader::DownloadConfig::default();
    let transport_config = downloader::HttpTransportConfig::default();
    download_to(id_or_collection, &root, &config, &transport_config, false)
}

// DD:DQ-154 — Provide a fully injected top-level download entry point with zero global state.
/// Download an NLTK data package or collection into `download_dir` using explicit configuration.
///
/// When `force` is `false`, packages already reporting [`downloader::InstallStatus::Installed`]
/// are skipped without re-fetching. Returns the list of target package IDs.
#[cfg(feature = "http")]
pub fn download_to(
    id_or_collection: &str,
    download_dir: &pathsec::SafeRoot,
    config: &downloader::DownloadConfig,
    transport_config: &downloader::HttpTransportConfig,
    force: bool,
) -> Result<Vec<String>> {
    let transport = downloader::HttpClientTransport::new(transport_config.clone());
    let dl = downloader::Downloader::new(transport, config.clone());
    let index = dl.fetch_index()?;
    dl.download(&index, id_or_collection, download_dir, force)
}

/// Deterministic frequency distributions, statistical estimators, and base-2 log utilities.
pub mod probability {
    // DD:DQ-39 — Explicitly re-export layer-1 probability module symbols on the nltk facade.
    pub use nltk_resf_core::probability::{
        ConditionalFreqDist, ConditionalProbDist, ConditionalProbDistI,
        DEFAULT_KNESER_NEY_DISCOUNT, DEFAULT_SGT_CONFIDENCE_FACTOR, DictionaryConditionalProbDist,
        DictionaryProbDist, ELEProbDist, FreqDist, KneserNeyProbDist, LaplaceProbDist,
        LidstoneProbDist, MLEProbDist, NINF, ProbDistI, SimpleGoodTuringProbDist, UniformProbDist,
        WittenBellProbDist, add_logs, entropy, log_likelihood, sum_logs,
    };
}

/// Value-owned syntax trees, non-recursive bracketed parser, formatting, and tree transforms.
pub mod tree {
    // DD:DQ-39 — Explicitly re-export layer-1 tree module symbols on the nltk facade.
    pub use nltk_resf_core::tree::{
        CnfFactor, CnfOptions, CollapseUnaryOptions, DEFAULT_MAX_TREE_DEPTH,
        DEFAULT_MAX_TREE_NODES, ImmutableTree, ParentedView, PformatOptions, PrettyPrintOptions,
        ProbabilisticTree, Tree, TreeNode, TreeNodeMut, TreeNodeRef, TreeParseConfig, TreePosition,
        TreePositionOrder, UnCnfOptions, chomsky_normal_form, collapse_unary,
        un_chomsky_normal_form,
    };
}

/// Syntactic parsers (`ParserI`, `ProbabilisticParserI`, `FeatureParserI`, recursive descent,
/// shift-reduce, chart, Earley/incremental, Viterbi, `pchart`, `featurechart`, projective /
/// non-projective / transition dependency parsers, stateless `load_parser`) and dependency graphs.
pub mod parse {
    // DD:F-1 — Maintain Python NLTK `nltk.parse.DependencyGraph` surface continuity over layer-1 storage.
    // DD:DQ-39 — Explicitly re-export dependency graph types under `nltk::parse` and `nltk::parse::dependencygraph`.
    // DD:DQ-128 — Explicitly re-export layer-5 parse-1 traits, parsers, limits, and submodules without wildcards.
    // DD:DQ-136 — Extend nltk::parse with featurechart and projective/nonprojective/transition dependency parsers.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_core::dependency::{
        ConllParseConfig, ConllStyle, DependencyGraph, DependencyNode, DependencyTriple,
    };
    pub use nltk_resf_parse::limits::{
        DEFAULT_MAX_BEAM_SIZE, DEFAULT_MAX_CCG_CAT_DEPTH, DEFAULT_MAX_CHUNK_LOOPS,
        DEFAULT_MAX_EDGES, DEFAULT_MAX_PARSE_DEPTH, DEFAULT_MAX_PARSE_TREE_NODES,
        DEFAULT_MAX_PARSES, DEFAULT_MAX_STEPS, DEFAULT_MAX_TGREP_DEPTH,
        DEFAULT_MAX_TGREP_PATTERN_LEN, DEFAULT_MAX_TOKENS, DEFAULT_MAX_UNIFY_STEPS, ParseLimits,
    };
    pub use nltk_resf_parse::parse::{
        AveragedPerceptronTransitionScorer, BeamSearchChartParser, BottomUpChartParser,
        BottomUpLeftCornerChartParser, Chart, ChartParser, ChartRuleKind, ChartStrategy,
        Configuration, DEFAULT_PROJECTIVE_MAX_TOKENS, DEFAULT_TEST_COMMENT_CHARS,
        DEFAULT_TRANSITION_EPOCHS, DEFAULT_TRANSITION_SEED, DependencyScorerI, EarleyChartParser,
        Edge, ExpectedParseResult, FeatureBottomUpChartParser,
        FeatureBottomUpLeftCornerChartParser, FeatureChart, FeatureChartParser,
        FeatureChartRuleKind, FeatureChartStrategy, FeatureEarleyChartParser, FeatureEdge,
        FeatureIncrementalBottomUpChartParser, FeatureIncrementalBottomUpLeftCornerChartParser,
        FeatureIncrementalChartParser, FeatureIncrementalTopDownChartParser,
        FeatureLeftCornerChartParser, FeatureLeftCornerTable, FeatureParserI,
        FeatureTopDownChartParser, FeatureTree, FeatureTreeEdge, IncrementalBottomUpChartParser,
        IncrementalBottomUpLeftCornerChartParser, IncrementalChartParser,
        IncrementalLeftCornerChartParser, IncrementalTopDownChartParser, InsideChartParser,
        InstantiateVarsChart, LeafEdge, LeftCornerChartParser, LeftCornerTable, LoadedParser,
        LongestChartParser, NaiveBayesDependencyScorer, NonprojectiveDependencyParser,
        OracleExample, ParserI, ProbabilisticNonprojectiveDependencyParser,
        ProbabilisticNonprojectiveParser, ProbabilisticParserI,
        ProbabilisticProjectiveDependencyParser, ProjectiveDependencyParser, RandomChartParser,
        RdStepOutcome, RecursiveDescentParser, ShiftReduceParser, SrStepOutcome,
        SteppingChartParser, SteppingRecursiveDescentParser, SteppingShiftReduceParser,
        TopDownChartParser, TransitionMode, TransitionOp, TransitionParser, TransitionScorer,
        TreeEdge, UnsortedChartParser, ViterbiParser, extract_test_sentences,
        feature_tree_to_string_tree, is_feature_grammar_nonempty, load_parser,
        load_parser_with_finder, load_parser_with_options, taggedsent_to_conll,
        taggedsents_to_conll,
    };

    /// Core parser traits (`ParserI`, `ProbabilisticParserI`).
    pub mod api {
        pub use nltk_resf_parse::parse::api::{ParserI, ProbabilisticParserI};
    }

    /// Dependency graph data structures, CoNLL codecs, cycle detection, and DOT serialization.
    pub mod dependencygraph {
        pub use nltk_resf_core::dependency::{
            ConllParseConfig, ConllStyle, DEFAULT_MAX_DEPGRAPH_DEPTH, DEFAULT_MAX_DEPGRAPH_NODES,
            DEFAULT_TOP_RELATION_LABEL, DependencyGraph, DependencyNode, DependencyTriple,
        };
    }

    /// Iterative top-down `RecursiveDescentParser` and pure `SteppingRecursiveDescentParser`.
    pub mod recursivedescent {
        pub use nltk_resf_parse::parse::recursivedescent::{
            RdStepOutcome, RecursiveDescentParser, SteppingRecursiveDescentParser,
        };
    }

    /// Deterministic `ShiftReduceParser` and pure `SteppingShiftReduceParser`.
    pub mod shiftreduce {
        pub use nltk_resf_parse::parse::shiftreduce::{
            ShiftReduceParser, SrStepOutcome, SteppingShiftReduceParser,
        };
    }

    /// Deterministic `Chart`, `Edge`, `LeftCornerTable`, `ChartParser` strategy family, and `SteppingChartParser`.
    pub mod chart {
        pub use nltk_resf_parse::parse::chart::{
            BottomUpChartParser, BottomUpLeftCornerChartParser, Chart, ChartParser, ChartRuleKind,
            ChartStrategy, Edge, LeafEdge, LeftCornerChartParser, LeftCornerTable,
            SteppingChartParser, TopDownChartParser, TreeEdge,
        };
    }

    /// Incremental chart parsers and Jay Earley's `EarleyChartParser` (with epsilon rules).
    pub mod earleychart {
        pub use nltk_resf_parse::parse::earleychart::{
            EarleyChartParser, IncrementalBottomUpChartParser,
            IncrementalBottomUpLeftCornerChartParser, IncrementalChartParser,
            IncrementalLeftCornerChartParser, IncrementalTopDownChartParser,
        };
    }

    /// Bottom-up dynamic programming `ViterbiParser` over `PCFG`.
    pub mod viterbi {
        pub use nltk_resf_parse::parse::viterbi::ViterbiParser;
    }

    /// Probabilistic bottom-up chart parsers (`Inside`, `Random`, `Unsorted`, `Longest`, `BeamSearch`).
    pub mod pchart {
        pub use nltk_resf_parse::parse::pchart::{
            BeamSearchChartParser, InsideChartParser, LongestChartParser, RandomChartParser,
            UnsortedChartParser,
        };
    }

    /// Stateless `load_parser*`, `extract_test_sentences`, and CWE-93-safe CoNLL converters.
    pub mod util {
        pub use nltk_resf_parse::parse::util::{
            DEFAULT_TEST_COMMENT_CHARS, ExpectedParseResult, LoadedParser, extract_test_sentences,
            load_parser, load_parser_with_finder, load_parser_with_options, taggedsent_to_conll,
            taggedsents_to_conll,
        };
    }

    /// Feature-based chart and Earley parsers (`FeatureTree`, `FeatureParserI`, `FeatureChart`,
    /// `InstantiateVarsChart`, and `Feature*ChartParser` strategies).
    pub mod featurechart {
        pub use nltk_resf_parse::parse::featurechart::{
            FeatureBottomUpChartParser, FeatureBottomUpLeftCornerChartParser, FeatureChart,
            FeatureChartParser, FeatureChartRuleKind, FeatureChartStrategy,
            FeatureEarleyChartParser, FeatureEdge, FeatureIncrementalBottomUpChartParser,
            FeatureIncrementalBottomUpLeftCornerChartParser, FeatureIncrementalChartParser,
            FeatureIncrementalTopDownChartParser, FeatureLeftCornerChartParser,
            FeatureLeftCornerTable, FeatureParserI, FeatureTopDownChartParser, FeatureTree,
            FeatureTreeEdge, InstantiateVarsChart, feature_tree_to_string_tree,
            is_feature_grammar_nonempty,
        };
    }

    /// Rule-based and probabilistic projective dependency parsers.
    pub mod projectivedependencyparser {
        pub use nltk_resf_parse::parse::projectivedependencyparser::{
            DEFAULT_PROJECTIVE_MAX_TOKENS, ProbabilisticProjectiveDependencyParser,
            ProjectiveDependencyParser,
        };
    }

    /// Rule-based and Chu-Liu/Edmonds probabilistic non-projective dependency parsers.
    pub mod nonprojectivedependencyparser {
        pub use nltk_resf_parse::parse::nonprojectivedependencyparser::{
            DependencyScorerI, NaiveBayesDependencyScorer, NonprojectiveDependencyParser,
            ProbabilisticNonprojectiveDependencyParser, ProbabilisticNonprojectiveParser,
        };
    }

    /// Pure safe Rust transition-based dependency parser (`ArcStandard`, `ArcEager`).
    pub mod transitionparser {
        pub use nltk_resf_parse::parse::transitionparser::{
            AveragedPerceptronTransitionScorer, Configuration, DEFAULT_TRANSITION_EPOCHS,
            DEFAULT_TRANSITION_SEED, OracleExample, TransitionMode, TransitionOp, TransitionParser,
            TransitionScorer,
        };
    }
}

/// Safe Rust arena-graph feature structures, unification, subsumption, and FVM formatting.
pub mod featstruct {
    // DD:DQ-48 — Explicitly re-export layer-1 featstruct module symbols on the nltk facade.
    pub use nltk_resf_core::featstruct::{
        Bindings, DEFAULT_MAX_FSTRUCT_DEPTH, DEFAULT_MAX_FSTRUCT_NODES, DEFAULT_MAX_UNIFY_STEPS,
        FeatDict, FeatKey, FeatList, FeatNode, FeatStruct, FeatStructParseConfig, FeatValue,
        NodeId, UnifyConfig, find_variables, remove_variables, rename_variables,
        substitute_bindings, subsumes, unify, unify_with_config,
    };
}

/// Formal grammars (`CFG`, `PCFG`, `FeatureGrammar`, `DependencyGrammar`) and resource decoders.
pub mod grammar {
    // DD:DQ-48 — Explicitly re-export layer-1 grammar module symbols and ResourceDecoder adapters.
    pub use nltk_resf_core::grammar::{
        CFG, CfgDecoder, DEFAULT_CNF_PADDING, DEFAULT_MAX_DEP_TOKEN_LEN,
        DEFAULT_MAX_GRAMMAR_LINE_LEN, DEFAULT_MAX_GRAMMAR_PRODUCTIONS, DEFAULT_PROB_TOLERANCE,
        DependencyGrammar, DependencyGrammarDecoder, DependencyProduction, FeatureGrammar,
        FeatureGrammarDecoder, FeatureProduction, FeatureSymbol, GrammarParseConfig, Nonterminal,
        PCFG, PcfgDecoder, ProbabilisticDependencyGrammar, ProbabilisticProduction, Production,
        Symbol, induce_pcfg, nonterminals,
    };
}

/// Formal semantic interpretation (`logic`, `evaluate`, `cooper_storage`, `util`, `drt`,
/// `linearlogic`, `glue`, `relextract`, `skolemize`, `hole`, and `lfg`).
pub mod sem {
    // DD:F-1 — Maintain Python NLTK `nltk.sem.logic` surface continuity over layer-1 storage.
    // DD:DQ-48 — Explicitly re-export core logic symbols under `nltk::sem` and `nltk::sem::logic`.
    // DD:DQ-148 — Expand `nltk::sem` with layer-6 semantics modules and explicit re-exports without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_core::logic::{Expression, LogicDecoder, Type, Variable, read_logic};
    pub use nltk_resf_semantics::limits::{
        DEFAULT_MAX_ANAPHORA_OPERATIONS, DEFAULT_MAX_COOPER_READINGS, DEFAULT_MAX_DRS_DEPTH,
        DEFAULT_MAX_EVAL_DOMAIN_SIZE, DEFAULT_MAX_GLUE_PREMISES, DEFAULT_MAX_SATISFY_OPERATIONS,
        DEFAULT_MAX_VALUATION_TUPLE_LEN, SemanticsLimits,
    };
    pub use nltk_resf_semantics::sem::skolemize::skolemize;
    pub use nltk_resf_semantics::sem::{
        Assignment, BindingDict, Constraint, CooperStore, DEFAULT_MAX_LINEAR_LOGIC_DEPTH, DRS,
        DrtExpression, DrtGlue, DrtGlueFormula, DrtParser, EvalValue, FStructValue, FStructure,
        Glue, GlueDict, GlueFormula, HoleSemantics, LinearLogicExpression, LinearLogicParser,
        Model, RelCorpus, RelDict, RelDoc, RelToken, SemiRel, Valuation, ValuationDecoder,
        ValuationValue, arity, class_abbrev, clause, evaluate_sents, evaluate_sents_with,
        evaluate_sents_with_finder, evaluate_sents_with_grammar, expand_ne_class, extract_rels,
        hole_readings, hole_readings_with_finder, hole_readings_with_parser,
        hole_readings_with_parser_and_limits, interpret_sents, interpret_sents_with,
        interpret_sents_with_finder, interpret_sents_with_grammar, is_rel, list2sym,
        max_binder_depth, parse_sents, parse_sents_with, parse_sents_with_finder,
        parse_sents_with_grammar, parse_with_bindops, parse_with_bindops_with_finder,
        parse_with_bindops_with_parser, read_sents_from_root, read_sents_str,
        read_sents_with_finder, read_valuation, read_valuation_with_limits, resolve_anaphora,
        resolve_anaphora_with_limits, root_semrep, rtuple, semi_rel2reldict, set2rel,
        skolem_function, skolemize_with_max_nodes, to_cnf, tree2semi_rel, tree2semi_rel_untagged,
    };

    /// Pure first-order predicate logic, lambda calculus, bounded beta reduction, and type checking.
    pub mod logic {
        pub use nltk_resf_core::logic::{
            DEFAULT_MAX_BETA_STEPS, DEFAULT_MAX_EXPR_NODES, DEFAULT_MAX_LOGIC_DEPTH,
            DEFAULT_MAX_LOGIC_NODES, Expression, LogicDecoder, LogicParseConfig, ReduceConfig,
            Type, Variable, read_logic, unique_variable,
        };
    }

    /// Three-valued first-order model-theoretic evaluation (`Valuation`, `Assignment`, `Model`).
    pub mod evaluate {
        pub use nltk_resf_semantics::sem::evaluate::{
            Assignment, EvalValue, Model, Valuation, ValuationDecoder, ValuationValue, arity,
            is_rel, max_binder_depth, read_valuation, read_valuation_with_limits, set2rel,
        };
    }

    /// Cooper storage quantifier scope ambiguity resolution (`CooperStore`, `parse_with_bindops*`).
    pub mod cooper_storage {
        pub use nltk_resf_semantics::sem::cooper_storage::{
            CooperStore, parse_with_bindops, parse_with_bindops_with_finder,
            parse_with_bindops_with_parser,
        };
    }

    /// Stateless batch parsing, interpretation, evaluation, and sandboxed sentence readers.
    pub mod util {
        pub use nltk_resf_semantics::sem::util::{
            evaluate_sents, evaluate_sents_with, evaluate_sents_with_finder,
            evaluate_sents_with_grammar, interpret_sents, interpret_sents_with,
            interpret_sents_with_finder, interpret_sents_with_grammar, parse_sents,
            parse_sents_with, parse_sents_with_finder, parse_sents_with_grammar,
            read_sents_from_root, read_sents_str, read_sents_with_finder, root_semrep,
        };
    }

    /// Discourse Representation Theory (`DrtExpression`, `DRS`, `DrtParser`, `resolve_anaphora`).
    pub mod drt {
        pub use nltk_resf_semantics::sem::drt::{
            DRS, DrtExpression, DrtParser, resolve_anaphora, resolve_anaphora_with_limits,
        };
    }

    /// Linear logic expressions, bindings, unification, and Iddo Lev compilation.
    pub mod linearlogic {
        pub use nltk_resf_semantics::sem::linearlogic::{
            BindingDict, CompiledAssumption, CompiledLinearLogic, DEFAULT_MAX_LINEAR_LOGIC_DEPTH,
            LinearLogicExpression, LinearLogicParser,
        };
    }

    /// Glue Semantics (`GlueFormula`, `GlueDict`, `Glue`, `DrtGlueFormula`, `DrtGlue`).
    pub mod glue {
        pub use nltk_resf_semantics::sem::glue::{
            DrtGlue, DrtGlueFormula, Glue, GlueDict, GlueFormula,
        };
    }

    /// Linear-time relation extraction over chunk trees and IEER documents.
    pub mod relextract {
        pub use nltk_resf_semantics::sem::relextract::{
            RelCorpus, RelDict, RelDoc, RelToken, SemiRel, class_abbrev, clause, expand_ne_class,
            extract_rels, list2sym, rtuple, semi_rel2reldict, tree2semi_rel,
            tree2semi_rel_untagged,
        };
    }

    /// Pure first-order Skolemization and CNF conversion.
    pub mod skolemize {
        pub use nltk_resf_semantics::sem::skolemize::{
            skolem_function, skolemize, skolemize_with_max_nodes, to_cnf,
        };
    }

    /// Hole Semantics underspecified scope plugging (`HoleSemantics`, `Constraint`, `hole_readings*`).
    pub mod hole {
        pub use nltk_resf_semantics::sem::hole::{
            Constraint, HoleSemantics, hole_readings, hole_readings_with_finder,
            hole_readings_with_parser, hole_readings_with_parser_and_limits,
        };
    }

    /// Lexical Functional Grammar (`FStructure`, `FStructValue`) dependency conversion.
    pub mod lfg {
        pub use nltk_resf_semantics::sem::lfg::{FStructValue, FStructure};
    }
}

/// Tokenizers, UTF-8 span alignment, Punkt sentence boundary detection, stateless
/// `sent_tokenize`/`word_tokenize` entry points, and recovered corpus-dependent tokenizers
/// (`TextTilingTokenizer`, `NISTTokenizer`).
pub mod tokenize {
    // DD:DQ-58 — Explicitly re-export layer-2 tokenize module symbols without wildcard re-exports.
    // DD:DQ-118 — Re-export layer-4 TextTilingTokenizer and NISTTokenizer under nltk::tokenize.
    // DD:DQ-119 — Integrate recovered corpus-dependent tokenizers explicitly into nltk::tokenize.
    pub use nltk_resf_nlp::tokenize::{
        CutoffPolicy, DEFAULT_TEXTTILING_K, DEFAULT_TEXTTILING_SMOOTHING_ROUNDS,
        DEFAULT_TEXTTILING_SMOOTHING_WIDTH, DEFAULT_TEXTTILING_W, MAX_TEXTTILING_TEXT_LEN,
        MIN_PARAGRAPH_CHARS, NISTTokenizer, PERLUNIPROPS_RESOURCE_DIR, SimilarityMethod,
        SmoothingWindow, TextTilingConfig, TextTilingDemoOutput, TextTilingTokenizer, smooth,
        xml_unescape,
    };
    pub use nltk_resf_text::tokenize::{
        BlanklineTokenizer, Blanklines, CharTokenizer, DEFAULT_LEGAL_FREQUENCY_THRESHOLD,
        DEFAULT_MAX_SEXPR_DEPTH, DEFAULT_MAX_SYLLABLE_TOKEN_LEN, DEFAULT_MAX_TOKENIZE_INPUT_BYTES,
        DEFAULT_PUNKT_ABBREV, DEFAULT_PUNKT_ABBREV_BACKOFF, DEFAULT_PUNKT_COLLOCATION,
        DEFAULT_PUNKT_IGNORE_ABBREV_PENALTY, DEFAULT_PUNKT_INCLUDE_ABBREV_COLLOCS,
        DEFAULT_PUNKT_INCLUDE_ALL_COLLOCS, DEFAULT_PUNKT_MIN_COLLOC_FREQ,
        DEFAULT_PUNKT_SENT_STARTER, LegalitySyllableTokenizer, LineTokenizer,
        MAX_PUNKT_LANGUAGE_LEN, MWETokenizer, NLTKWordTokenizer, ORTHO_BEG_LC, ORTHO_BEG_UC,
        ORTHO_LC, ORTHO_MID_LC, ORTHO_MID_UC, ORTHO_UC, ORTHO_UNK_LC, ORTHO_UNK_UC, PunktDecision,
        PunktDecoder, PunktLanguageVars, PunktParameters, PunktSentenceTokenizer, PunktTabFiles,
        PunktTrainConfig, PunktTrainer, RegexpTokenizer, SExprTokenizer, SpaceTokenizer,
        SyllableTokenizer, TabTokenizer, TokenizeLimits, TokenizerI, ToktokTokenizer,
        TreebankWordDetokenizer, TreebankWordTokenizer, TweetTokenizer, TweetTokenizerConfig,
        WhitespaceTokenizer, WordPunctTokenizer, align_tokens, blankline_tokenize,
        byte_spans_to_char_spans, casual_tokenize, format_debug_decision, line_tokenize,
        punkt_model_available, punkt_model_available_with_finder, reduce_lengthening,
        regexp_span_tokenize, regexp_tokenize, remove_handles, sent_tokenize, sent_tokenize_with,
        sent_tokenize_with_finder, sexpr_tokenize, spans_to_relative, string_span_tokenize,
        word_tokenize, word_tokenize_with, word_tokenize_with_finder, wordpunct_tokenize,
    };
}

/// Pure-Rust stemming algorithms (`Porter`, `Snowball` 16 languages, `Lancaster`, `Regexp`,
/// `ISRI`, `RSLP`, `Cistem`, `ARLSTem`, `ARLSTem2`), the thread-safe `StemmerI` trait,
/// and the stateless WordNet lemmatizer (`WordNetLemmatizer`).
pub mod stem {
    // DD:DQ-68 — Explicitly re-export layer-2 pure stemmers without wildcard re-exports.
    // DD:DQ-87 — Re-export layer-3 WordNetLemmatizer under nltk::stem for Python NLTK path continuity.
    // DD:DQ-90 — Integrate WordNetLemmatizer into the top-level nltk::stem facade explicitly.
    pub use nltk_resf_corpus::lemmatizer::WordNetLemmatizer;
    pub use nltk_resf_text::stem::{
        ARLSTem, ARLSTem2, Cistem, DEFAULT_LANCASTER_MAX_ITERATIONS,
        DEFAULT_LANCASTER_MAX_WORD_LEN, DEFAULT_MAX_STEM_TOKEN_LEN, ISRIStemmer, LancasterStemmer,
        PorterMode, PorterStemmer, RSLPStemmer, RegexpStemmer, SnowballLanguage, SnowballStemmer,
        StemmerI,
    };
}

/// Evaluation metrics for strings, classification, inter-annotator agreement,
/// text segmentation, rank correlation, stemmer quality, and N-gram association.
pub mod metrics {
    // DD:DQ-68 — Explicitly re-export flat layer-2 metrics symbols without shadowing probability::log_likelihood.
    pub use nltk_resf_text::metrics::{
        Annotation, AnnotationTask, ApproxRandResult, BigramAssocMeasures, BigramContingency,
        BigramMeasure, ConfusionMatrix, CustomDistance, DEFAULT_MAX_EDIT_DISTANCE_LEN,
        DEFAULT_MI_LIKE_POWER, DEFAULT_RANK_GAP, EditDistanceConfig, EvaluateOptions,
        MAX_AGREEMENT_LABELS, MAX_APPROXRAND_SHUFFLES, MAX_GHD_INPUT_LEN, Paice,
        PrettyFormatOptions, QuadgramAssocMeasures, QuadgramContingency, QuadgramMeasure, SMALL,
        TrigramAssocMeasures, TrigramContingency, TrigramMeasure, accuracy, approxrand,
        binary_distance, edit_distance, edit_distance_align, edit_distance_align_with_config,
        edit_distance_with_config, f_measure, fractional_presence, get_words_from_dictionary, ghd,
        ghd_str, interval_distance, jaccard_distance, jaro_similarity,
        jaro_similarity_with_max_len, jaro_winkler_similarity,
        jaro_winkler_similarity_with_max_len, log_likelihood, masi_distance, pk, pk_str, precision,
        presence, ranks_from_scores, ranks_from_sequence, recall, spearman_correlation, windowdiff,
        windowdiff_str,
    };

    /// String, set, scalar, Jaro/Jaro-Winkler, and sandboxed custom distance metrics.
    pub mod distance {
        pub use nltk_resf_text::metrics::distance::{
            CustomDistance, DEFAULT_MAX_EDIT_DISTANCE_LEN, EditDistanceConfig, binary_distance,
            edit_distance, edit_distance_align, edit_distance_align_with_config,
            edit_distance_with_config, fractional_presence, interval_distance, jaccard_distance,
            jaro_similarity, jaro_similarity_with_max_len, jaro_winkler_similarity,
            jaro_winkler_similarity_with_max_len, masi_distance, presence,
        };
    }

    /// Classification scores (`accuracy`, `precision`, `recall`, `f_measure`, `log_likelihood`, `approxrand`).
    pub mod scores {
        pub use nltk_resf_text::metrics::scores::{
            ApproxRandResult, MAX_APPROXRAND_SHUFFLES, accuracy, approxrand, f_measure,
            log_likelihood, precision, recall,
        };
    }

    /// Sparse O(n) deterministic confusion matrix and reporting helpers.
    pub mod confusionmatrix {
        pub use nltk_resf_text::metrics::confusionmatrix::{
            ConfusionMatrix, EvaluateOptions, PrettyFormatOptions,
        };
    }

    /// Inter-annotator agreement coefficients (`avg_Ao`, `S`, `pi`, `kappa`, `multi_kappa`, `alpha`, `weighted_kappa`).
    pub mod agreement {
        pub use nltk_resf_text::metrics::agreement::{
            Annotation, AnnotationTask, MAX_AGREEMENT_LABELS,
        };
    }

    /// Text segmentation metrics (`windowdiff`, `pk`, `ghd`).
    pub mod segmentation {
        pub use nltk_resf_text::metrics::segmentation::{
            MAX_GHD_INPUT_LEN, ghd, ghd_str, pk, pk_str, windowdiff, windowdiff_str,
        };
    }

    /// N-gram association measures (`Bigram`, `Trigram`, `Quadgram`) and contingency tables.
    pub mod association {
        pub use nltk_resf_text::metrics::association::{
            BigramAssocMeasures, BigramContingency, BigramMeasure, DEFAULT_MI_LIKE_POWER,
            QuadgramAssocMeasures, QuadgramContingency, QuadgramMeasure, SMALL,
            TrigramAssocMeasures, TrigramContingency, TrigramMeasure,
        };
    }

    /// Spearman rank correlation and ranking utilities.
    pub mod spearman {
        pub use nltk_resf_text::metrics::spearman::{
            DEFAULT_RANK_GAP, ranks_from_scores, ranks_from_sequence, spearman_correlation,
        };
    }

    /// Paice (1994) stemmer evaluation indices (`UI`, `OI`, `SW`, `ERRT`).
    pub mod paice {
        pub use nltk_resf_text::metrics::paice::{Paice, get_words_from_dictionary};
    }
}

/// Deterministic bigram, trigram, and quadgram collocation finders.
pub mod collocations {
    // DD:DQ-68 — Explicitly re-export layer-2 collocation finders without wildcard re-exports.
    pub use nltk_resf_text::collocations::{
        BigramCollocationFinder, MAX_COLLOCATION_WINDOW_SIZE, QuadgramCollocationFinder,
        TrigramCollocationFinder,
    };
}

/// Safe thread-safe corpus readers, pure-Rust encodings, lazy views, WordNet lexical engine,
/// structured semantic-role readers, and stateless 2-tier corpus loaders.
pub mod corpus {
    // DD:DQ-81 — Explicitly re-export 2-tier stateless corpus loaders without wildcard re-exports.
    // DD:DQ-90 — Explicitly re-export corpus-2 lexical and semantic-role loaders under nltk::corpus.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_corpus::{
        brown, brown_with_finder, cmudict, cmudict_with_finder, conll2000, conll2000_with_finder,
        conll2002, conll2002_with_finder, dependency_treebank, dependency_treebank_with_finder,
        framenet, framenet_with_finder, gutenberg, gutenberg_with_finder, knbc, knbc_with_finder,
        movie_reviews, movie_reviews_with_finder, names, names_with_finder, nombank,
        nombank_with_finder, opinion_lexicon, opinion_lexicon_with_finder, propbank,
        propbank_with_finder, qc, qc_with_finder, reuters, reuters_with_finder, semcor,
        semcor_with_finder, sentence_polarity, sentence_polarity_with_finder, sentiwordnet,
        sentiwordnet_with_finder, shakespeare, shakespeare_with_finder, stopwords,
        stopwords_with_finder, subjectivity, subjectivity_with_finder, swadesh,
        swadesh_with_finder, treebank, treebank_chunk, treebank_chunk_with_finder, treebank_raw,
        treebank_raw_with_finder, treebank_with_finder, twitter_samples,
        twitter_samples_with_finder, verbnet, verbnet_with_finder, verbnet3, verbnet3_with_finder,
        wordnet, wordnet_ic, wordnet_ic_with_finder, wordnet_with_finder, wordnet31,
        wordnet31_with_finder, words, words_with_finder,
    };

    /// WordNet 3.0/3.1 lexical database, OMW-1.4 multilingual lookups, `morphy`, and similarity metrics.
    pub mod wordnet {
        // DD:DQ-90 — Explicitly re-export WordNet types, POS constants, limits, and loaders under nltk::corpus::wordnet.
        pub use nltk_resf_corpus::limits::{
            DEFAULT_MAX_MORPHY_WORD_LEN, DEFAULT_MAX_WORDNET_CLOSURE_DEPTH,
            DEFAULT_MAX_WORDNET_PATHS, WordNetLimits,
        };
        pub use nltk_resf_corpus::loaders::{
            wordnet, wordnet_ic, wordnet_ic_with_finder, wordnet_with_finder, wordnet31,
            wordnet31_with_finder,
        };
        pub use nltk_resf_corpus::reader::wordnet::{
            ADJ, ADJ_SAT, ADV, Lemma, LemmaKey, NOUN, POS_LIST, Synset, SynsetId, VERB,
            VERB_FRAME_STRINGS, WORDNET_INF, WordNetCorpusReader, WordNetICCorpusReader, WordNetIc,
            WordNetPos, information_content, parse_wordnet_ic_str,
        };
    }

    /// Standard corpus reader traits, block utilities, encodings, limits, and concrete readers.
    pub mod reader {
        // DD:DQ-81 — Explicitly re-export corpus-1 common types and confirmed readers under nltk::corpus::reader.
        // DD:DQ-90 — Explicitly re-export corpus-2 lexical and semantic-role readers under nltk::corpus::reader.
        pub use nltk_resf_corpus::encoding::{CorpusEncoding, EncodingSpec};
        pub use nltk_resf_corpus::limits::{
            CorpusLimits, DEFAULT_CORPUS_MAX_FILE_BYTES, DEFAULT_CORPUS_MAX_FILES,
            DEFAULT_CORPUS_MAX_LINE_BYTES, DEFAULT_CORPUS_MAX_XML_BYTES,
            DEFAULT_CORPUS_MAX_XML_DEPTH, DEFAULT_MAX_MORPHY_WORD_LEN,
            DEFAULT_MAX_WORDNET_CLOSURE_DEPTH, DEFAULT_MAX_WORDNET_PATHS, WordNetLimits,
        };
        pub use nltk_resf_corpus::reader::{
            ADJ, ADJ_SAT, ADV, AnnotationLabel, AnnotationSet, BracketParseCorpusReader,
            BracketParseOptions, CMUDictCorpusReader, CategorizedBracketParseCorpusReader,
            CategorizedCorpusReader, CategorizedPlaintextCorpusReader,
            CategorizedSentencesCorpusReader, CategorizedTaggedCorpusReader, CategoryMap,
            CategorySource, ChunkNode, ChunkTree, ChunkedCorpusReader, ChunkedOptions,
            ChunkedParaSplit, ChunkedSentSplit, ConllChunkCorpusReader, ConllChunkNode,
            ConllChunkTree, ConllColumn, ConllCorpusReader, ConllOptions, CorpusBase,
            CorpusBlockIter, CorpusFilter, CorpusReader, CorpusRoot, CorpusView,
            DependencyCorpusReader, DetectBlocks, FeRelation, FileIdSpec, Frame, FrameElement,
            FrameIndexEntry, FrameNetCorpusReader, FrameRelation, FrameRelationType, FulltextDoc,
            FulltextDocIndexEntry, FulltextSentence, IobToken, KNBCorpusReader, KnbMorph, Lemma,
            LemmaKey, Lexeme, LexicalUnit, LexicalUnitIndexEntry, NOUN, NomBankCorpusReader,
            NombankInstance, OpinionLexiconCorpusReader, POS_LIST, PlaintextCorpusReader,
            PlaintextOptions, PropBankCorpusReader, PropbankInflection, PropbankInstance,
            PropbankPointer, PropbankRole, PropbankRoleset, SUPPORTED_VERBNET_VERSIONS, SemType,
            SemcorCorpusReader, SemcorTagMode, SentiSynset, SentiWordNetCorpusReader, SrlSpan,
            StopwordsCorpusReader, StringCategoryCorpusReader, SwadeshCorpusReader, Synset,
            SynsetId, TaggedCorpusReader, TaggedOptions, TaggedWord, TwitterCorpusReader, VERB,
            VERB_FRAME_STRINGS, VerbNetClass, VerbNetCorpusReader, VerbNetFrame, VerbNetMember,
            VerbNetRestriction, VerbNetSemanticArg, VerbNetSemanticPred, VerbNetSyntaxElement,
            VerbNetThemRole, WORDNET_INF, WordListCorpusReader, WordNetCorpusReader,
            WordNetICCorpusReader, WordNetIc, WordNetPos, XMLCorpusReader, curly_variants,
            default_knbc_morphs2str, information_content, parse_wordnet_ic_str,
            read_blankline_block, read_blankline_block_with_limit, read_line_block,
            read_line_block_with_limit, read_regexp_block, read_sexpr_block, read_whitespace_block,
            read_wordpunct_block, str2tuple, strip_wsj_prefix, tagged_treebank_para_block_reader,
            tagstr2tree, tuple2str,
        };
    }
}

/// Pure-Rust statistical and rule-based classifiers, non-pickle Maxent codecs, and `TextCat`.
pub mod classify {
    // DD:DQ-100 — Explicitly re-export layer-4 classify module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::classify::{
        BinaryMaxentFeatureEncoding, ClassifierI, ConditionalExponentialClassifier,
        DEFAULT_DECISION_TREE_DEPTH_CUTOFF, DEFAULT_DECISION_TREE_ENTROPY_CUTOFF,
        DEFAULT_DECISION_TREE_SUPPORT_CUTOFF, DEFAULT_MAXENT_MAX_ITER,
        DEFAULT_MAXENT_MAX_NEWTON_ITER, DEFAULT_MAXENT_NEWTON_CONVERGE,
        DEFAULT_POSITIVE_PROB_PRIOR, DEFAULT_TEXTCAT_OUT_OF_PLACE_PENALTY, DecisionTreeClassifier,
        DecisionTreeConfig, FeatureSet, FeatureValue, FiniteF64, MaxentAlgorithm, MaxentClassifier,
        MaxentDecoder, MaxentEncoder, MaxentFeatureEncoding, MaxentTabFiles, MaxentTrainConfig,
        MultiClassifierI, NaiveBayesClassifier, PositiveNaiveBayesClassifier, TextCat,
        TypedMaxentFeatureEncoding, accuracy, apply_features, apply_features_labeled,
        apply_features_lazy, attested_labels, load_maxent_params, load_maxent_params_with_limits,
        log_likelihood, save_maxent_params,
    };
    pub use nltk_resf_nlp::limits::{
        DEFAULT_MAX_FEATURES, DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_LABELS, DEFAULT_MAX_TREE_DEPTH,
        NlpLimits,
    };

    /// Core classifier interfaces (`ClassifierI`, `MultiClassifierI`), `FiniteF64`, and `FeatureSet`.
    pub mod api {
        pub use nltk_resf_nlp::classify::api::{
            ClassifierI, FeatureSet, FeatureValue, FiniteF64, MultiClassifierI,
        };
    }

    /// Naive Bayes classifier (`NaiveBayesClassifier`).
    pub mod naivebayes {
        pub use nltk_resf_nlp::classify::naivebayes::NaiveBayesClassifier;
    }

    /// Decision tree classifier (`DecisionTreeClassifier`, `DecisionTreeConfig`).
    pub mod decisiontree {
        pub use nltk_resf_nlp::classify::decisiontree::{
            DEFAULT_DECISION_TREE_DEPTH_CUTOFF, DEFAULT_DECISION_TREE_ENTROPY_CUTOFF,
            DEFAULT_DECISION_TREE_SUPPORT_CUTOFF, DecisionTreeClassifier, DecisionTreeConfig,
        };
    }

    /// Maximum Entropy classifier, GIS/IIS trainers, and non-pickle `tabdata` codecs.
    pub mod maxent {
        pub use nltk_resf_nlp::classify::maxent::{
            BinaryMaxentFeatureEncoding, ConditionalExponentialClassifier, DEFAULT_MAXENT_MAX_ITER,
            DEFAULT_MAXENT_MAX_NEWTON_ITER, DEFAULT_MAXENT_NEWTON_CONVERGE, MaxentAlgorithm,
            MaxentClassifier, MaxentDecoder, MaxentEncoder, MaxentFeatureEncoding, MaxentTabFiles,
            MaxentTrainConfig, TypedMaxentFeatureEncoding, load_maxent_params,
            load_maxent_params_with_limits, save_maxent_params,
        };
    }

    /// Positive-unlabeled binary Naive Bayes classifier (`PositiveNaiveBayesClassifier`).
    pub mod positivenaivebayes {
        pub use nltk_resf_nlp::classify::positivenaivebayes::{
            DEFAULT_POSITIVE_PROB_PRIOR, PositiveNaiveBayesClassifier,
        };
    }

    /// Character-trigram language identification (`TextCat`).
    pub mod textcat {
        pub use nltk_resf_nlp::classify::textcat::{DEFAULT_TEXTCAT_OUT_OF_PLACE_PENALTY, TextCat};
    }

    /// Classifier evaluation helpers (`accuracy`, `log_likelihood`, `apply_features`).
    pub mod util {
        pub use nltk_resf_nlp::classify::util::{
            accuracy, apply_features, apply_features_labeled, apply_features_lazy, attested_labels,
            log_likelihood,
        };
    }
}

/// Pure-Rust vector-space clustering (`KMeansClusterer`, `GAAClusterer`, `EMClusterer`),
/// pure-Rust SVD projection, distance metrics, and ASCII [`cluster::Dendrogram`].
pub mod cluster {
    // DD:DQ-100 — Explicitly re-export layer-4 cluster module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::cluster::{
        ClusterI, DEFAULT_EM_BIAS, DEFAULT_EM_CONV_THRESHOLD, DEFAULT_KMEANS_CONV_TEST, Dendrogram,
        DistanceMetric, EMClusterer, EmConfig, GAAClusterer, GaacConfig, KMeansClusterer,
        KMeansConfig, VectorSpaceConfig, cosine_distance, euclidean_distance,
    };
    pub use nltk_resf_nlp::limits::{
        DEFAULT_MAX_CLUSTERS, DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_VECTOR_DIM, DEFAULT_MAX_VECTORS,
        NlpLimits,
    };

    /// Core clustering interface (`ClusterI`) and vector-space configuration (`VectorSpaceConfig`).
    pub mod api {
        pub use nltk_resf_nlp::cluster::api::{ClusterI, VectorSpaceConfig};
    }

    /// Distance metrics (`euclidean_distance`, `cosine_distance`, `DistanceMetric`) and `Dendrogram`.
    pub mod util {
        pub use nltk_resf_nlp::cluster::util::{
            Dendrogram, DistanceMetric, cosine_distance, euclidean_distance,
        };
    }

    /// Seeded deterministic K-Means clusterer (`KMeansClusterer`, `KMeansConfig`).
    pub mod kmeans {
        pub use nltk_resf_nlp::cluster::kmeans::{
            DEFAULT_KMEANS_CONV_TEST, KMeansClusterer, KMeansConfig,
        };
    }

    /// Group Average Agglomerative clusterer (`GAAClusterer`, `GaacConfig`).
    pub mod gaac {
        pub use nltk_resf_nlp::cluster::gaac::{GAAClusterer, GaacConfig};
    }

    /// Gaussian Mixture EM clusterer (`EMClusterer`, `EmConfig`).
    pub mod em {
        pub use nltk_resf_nlp::cluster::em::{
            DEFAULT_EM_BIAS, DEFAULT_EM_CONV_THRESHOLD, EMClusterer, EmConfig,
        };
    }
}

/// Pure-Rust deterministic n-gram language models, vocabulary, counter, preprocessing, and smoothing.
pub mod lm {
    // DD:DQ-100 — Explicitly re-export layer-4 lm module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::limits::{
        DEFAULT_MAX_DISTINCT_NGRAMS, DEFAULT_MAX_GENERATE_TOKENS, DEFAULT_MAX_NGRAM_ORDER,
        NlpLimits,
    };
    pub use nltk_resf_nlp::lm::{
        AbsoluteDiscounting, AbsoluteDiscountingInterpolated, DEFAULT_ABSOLUTE_DISCOUNT,
        DEFAULT_KNESER_NEY_DISCOUNT, DEFAULT_LEFT_PAD_SYMBOL, DEFAULT_RIGHT_PAD_SYMBOL,
        DEFAULT_STUPID_BACKOFF_ALPHA, DEFAULT_UNK_CUTOFF, DEFAULT_UNK_LABEL,
        InterpolatedLanguageModel, KneserNey, KneserNeyInterpolated, LanguageModel, Laplace,
        Lidstone, MLE, NEG_INF, NgramCounter, NgramSentences, POS_INF, Smoothing, StupidBackoff,
        Vocabulary, VocabularyConfig, WittenBell, WittenBellInterpolated, log_base2, pad_both_ends,
        padded_everygram_pipeline, padded_everygrams,
    };

    /// Language model trait (`LanguageModel`) and base-2 log scoring constants (`NEG_INF`, `log_base2`).
    pub mod api {
        pub use nltk_resf_nlp::lm::api::{LanguageModel, NEG_INF, POS_INF, log_base2};
    }

    /// Deterministic token vocabulary (`Vocabulary`, `VocabularyConfig`).
    pub mod vocabulary {
        pub use nltk_resf_nlp::lm::vocabulary::{
            DEFAULT_UNK_CUTOFF, DEFAULT_UNK_LABEL, Vocabulary, VocabularyConfig,
        };
    }

    /// Multi-order n-gram counter (`NgramCounter`).
    pub mod counter {
        pub use nltk_resf_nlp::lm::counter::NgramCounter;
    }

    /// Sentence padding and everygram pipeline utilities.
    pub mod preprocessing {
        pub use nltk_resf_nlp::lm::preprocessing::{
            DEFAULT_LEFT_PAD_SYMBOL, DEFAULT_RIGHT_PAD_SYMBOL, NgramSentences, pad_both_ends,
            padded_everygram_pipeline, padded_everygrams,
        };
    }

    /// Smoothing trait (`Smoothing`) and estimators (`WittenBell`, `AbsoluteDiscounting`, `KneserNey`).
    pub mod smoothing {
        pub use nltk_resf_nlp::lm::smoothing::{
            AbsoluteDiscounting, DEFAULT_ABSOLUTE_DISCOUNT, DEFAULT_KNESER_NEY_DISCOUNT, KneserNey,
            Smoothing, WittenBell,
        };
    }

    /// Concrete language models (`MLE`, `Lidstone`, `Laplace`, `StupidBackoff`, interpolated models).
    pub mod models {
        pub use nltk_resf_nlp::lm::models::{
            AbsoluteDiscountingInterpolated, DEFAULT_STUPID_BACKOFF_ALPHA,
            InterpolatedLanguageModel, KneserNeyInterpolated, Laplace, Lidstone, MLE,
            StupidBackoff, WittenBellInterpolated,
        };
    }
}

/// Transformation-based learning primitives (`Feature`, `FeatureKind`, `Template`, `TagRule`, `error_list`).
pub mod tbl {
    // DD:DQ-110 — Explicitly re-export layer-4 tbl module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::limits::{DEFAULT_MAX_RULES, DEFAULT_MAX_TEMPLATES, NlpLimits};
    pub use nltk_resf_nlp::tbl::{Feature, FeatureKind, RuleFormat, TagRule, Template, error_list};

    /// TBL feature definitions (`Feature`, `FeatureKind`).
    pub mod feature {
        pub use nltk_resf_nlp::tbl::feature::{Feature, FeatureKind};
    }

    /// TBL rule templates (`Template`).
    pub mod template {
        pub use nltk_resf_nlp::tbl::template::Template;
    }

    /// TBL transformation rules (`TagRule`, `RuleFormat`).
    pub mod rule {
        pub use nltk_resf_nlp::tbl::rule::{RuleFormat, TagRule};
    }

    /// TBL mismatch reporting (`error_list`).
    pub mod erroranalysis {
        pub use nltk_resf_nlp::tbl::erroranalysis::error_list;
    }
}

/// Part-of-speech taggers (`TaggerI`, sequential backoff, Brill, HMM + `MutableProbDist`, TnT,
/// `PerceptronTagger`), stateless tagset mapping, and 3-tier `pos_tag`/`pos_tag_sents`.
pub mod tag {
    // DD:DQ-110 — Explicitly re-export layer-4 tag module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::limits::{
        DEFAULT_MAX_BACKOFF_DEPTH, DEFAULT_MAX_HMM_STATES, DEFAULT_MAX_RULES,
        DEFAULT_MAX_TAG_SENTENCE_LEN, DEFAULT_MAX_TEMPLATES, DEFAULT_MAX_TNT_BEAM, NlpLimits,
    };
    pub use nltk_resf_nlp::tag::{
        AMBIGUITY_THRESHOLD, AffixTagger, AveragedPerceptron, BackoffTagger, BigramTagger,
        BrillTagger, BrillTaggerTrainer, BrillTrainConfig, BrillTrainStats,
        ClassifierBasedPOSTagger, ClassifierBasedTagger, DEFAULT_AFFIX_LENGTH,
        DEFAULT_BRILL_MAX_RULES, DEFAULT_BRILL_MIN_SCORE, DEFAULT_CONTEXT_CUTOFF,
        DEFAULT_HMM_BAUM_WELCH_MAX_ITER, DEFAULT_HMM_CONVERGENCE_LOGPROB,
        DEFAULT_HMM_LIDSTONE_GAMMA, DEFAULT_HMM_SEED, DEFAULT_MIN_STEM_LENGTH,
        DEFAULT_PERCEPTRON_ITERATIONS, DEFAULT_PERCEPTRON_LANG, DEFAULT_PERCEPTRON_SEED,
        DEFAULT_PERCEPTRON_TAGGER_NAME, DEFAULT_SENT_MARKS, DEFAULT_TNT_BEAM,
        DEFAULT_TNT_MAX_SUFFIX_LEN, DEFAULT_TNT_SUFFIX_MAX_FREQ, DEFAULT_UNKNOWN_TAG,
        DefaultTagger, END_TOKENS, FREQUENCY_THRESHOLD, FeatureDetector, HiddenMarkovModelTagger,
        HiddenMarkovModelTrainer, HmmBaumWelchConfig, MutableProbDist, NgramContext, NgramTagger,
        PerceptronModelFiles, PerceptronTagger, PerceptronTrainConfig, RegexpTagger, START_TOKENS,
        SUPPORTED_POS_TAG_LANGUAGES, TNT_UNKNOWN_TAG, TagMetrics, TaggedToken, TaggerI,
        TagsetMapping, TnT, TnTConfig, TrigramTagger, UNIVERSAL_TAGS, UNIVERSAL_UNKNOWN_TAG,
        UnigramTagger, basic_sent_chop, brill24, fntbl37, map_tag, map_tag_with,
        map_tag_with_finder, nltkdemo18, nltkdemo18plus, pos_tag, pos_tag_sents,
        pos_tag_sents_with, pos_tag_sents_with_finder, pos_tag_with, pos_tag_with_finder,
        str2tuple, tuple2str, untag, untag_refs,
    };

    /// Core tagger interface (`TaggerI`) and per-tag metrics (`TagMetrics`).
    pub mod api {
        pub use nltk_resf_nlp::tag::api::{TagMetrics, TaggedToken, TaggerI};
    }

    /// Tagging utilities (`str2tuple`, `tuple2str`, `untag`, `untag_refs`).
    pub mod util {
        pub use nltk_resf_nlp::tag::util::{str2tuple, tuple2str, untag, untag_refs};
    }

    /// Stateless POS tagset mapping (`TagsetMapping`, `map_tag*`).
    pub mod mapping {
        pub use nltk_resf_nlp::tag::mapping::{
            DEFAULT_UNKNOWN_TAG, TagsetMapping, UNIVERSAL_TAGS, UNIVERSAL_UNKNOWN_TAG, map_tag,
            map_tag_with, map_tag_with_finder,
        };
    }

    /// Sequential backoff and classifier-based taggers.
    pub mod sequential {
        pub use nltk_resf_nlp::tag::sequential::{
            AffixTagger, BackoffTagger, BigramTagger, ClassifierBasedPOSTagger,
            ClassifierBasedTagger, DEFAULT_AFFIX_LENGTH, DEFAULT_CONTEXT_CUTOFF,
            DEFAULT_MIN_STEM_LENGTH, DefaultTagger, FeatureDetector, NgramContext, NgramTagger,
            RegexpTagger, TrigramTagger, UnigramTagger,
        };
    }

    /// Brill transformational tagger and built-in template presets.
    pub mod brill {
        pub use nltk_resf_nlp::tag::brill::{
            BrillTagger, BrillTrainStats, brill24, fntbl37, nltkdemo18, nltkdemo18plus,
        };
    }

    /// Deterministic fast Brill tagger trainer (`BrillTaggerTrainer`, `BrillTrainConfig`).
    pub mod brill_trainer {
        pub use nltk_resf_nlp::tag::brill_trainer::{
            BrillTaggerTrainer, BrillTrainConfig, DEFAULT_BRILL_MAX_RULES, DEFAULT_BRILL_MIN_SCORE,
        };
    }

    /// Hidden Markov Model tagger, trainer, and recovered `MutableProbDist`.
    pub mod hmm {
        pub use nltk_resf_nlp::tag::hmm::{
            DEFAULT_HMM_BAUM_WELCH_MAX_ITER, DEFAULT_HMM_CONVERGENCE_LOGPROB,
            DEFAULT_HMM_LIDSTONE_GAMMA, DEFAULT_HMM_SEED, HiddenMarkovModelTagger,
            HiddenMarkovModelTrainer, HmmBaumWelchConfig, MutableProbDist,
        };
    }

    /// Brants (2000) Trigrams'n'Tags (`TnT`) statistical POS tagger.
    pub mod tnt {
        pub use nltk_resf_nlp::tag::tnt::{
            DEFAULT_SENT_MARKS, DEFAULT_TNT_BEAM, DEFAULT_TNT_MAX_SUFFIX_LEN,
            DEFAULT_TNT_SUFFIX_MAX_FREQ, TNT_UNKNOWN_TAG, TnT, TnTConfig, basic_sent_chop,
        };
    }

    /// Averaged Perceptron POS tagger and non-pickle JSON parameter codecs.
    pub mod perceptron {
        pub use nltk_resf_nlp::tag::perceptron::{
            AMBIGUITY_THRESHOLD, AveragedPerceptron, DEFAULT_PERCEPTRON_ITERATIONS,
            DEFAULT_PERCEPTRON_LANG, DEFAULT_PERCEPTRON_SEED, DEFAULT_PERCEPTRON_TAGGER_NAME,
            END_TOKENS, FREQUENCY_THRESHOLD, PerceptronModelFiles, PerceptronTagger,
            PerceptronTrainConfig, START_TOKENS,
        };
    }
}

/// Stateless sentiment analysis: rule-based VADER (`vader`), negation/feature utilities (`util`),
/// and classifier-backed [`sentiment::SentimentAnalyzer`].
pub mod sentiment {
    // DD:DQ-119 — Explicitly re-export layer-4 sentiment module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::sentiment::{
        B_DECR, B_INCR, BOOSTER_DICT, C_INCR, CLAUSE_PUNCT_PATTERN, DEFAULT_SPLIT_SEED, HAPPY,
        N_SCALAR, NEGATE, NEGATION_PATTERN, PUNC_LIST, PolarityScores, SAD, SPECIAL_CASE_IDIOMS,
        SentiText, SentimentAnalyzer, SentimentFeatureExtractor, SentimentIntensityAnalyzer,
        VADER_LEXICON_RESOURCE, VADER_NORMALIZE_ALPHA, extract_bigram_feats, extract_unigram_feats,
        mark_negation, negated, normalize, scalar_inc_dec, split_train_test,
        split_train_test_with_seed,
    };

    /// VADER rule-based sentiment intensity analysis (`SentimentIntensityAnalyzer`, `SentiText`, `PolarityScores`).
    pub mod vader {
        pub use nltk_resf_nlp::sentiment::vader::{
            B_DECR, B_INCR, BOOSTER_DICT, C_INCR, N_SCALAR, NEGATE, PUNC_LIST, PolarityScores,
            SPECIAL_CASE_IDIOMS, SentiText, SentimentIntensityAnalyzer, VADER_LEXICON_RESOURCE,
            VADER_NORMALIZE_ALPHA, negated, normalize, scalar_inc_dec,
        };
    }

    /// Sentiment feature extraction, negation marking, and seeded deterministic train/test splitting.
    pub mod util {
        pub use nltk_resf_nlp::sentiment::util::{
            CLAUSE_PUNCT_PATTERN, DEFAULT_SPLIT_SEED, HAPPY, NEGATION_PATTERN, SAD,
            extract_bigram_feats, extract_unigram_feats, mark_negation, split_train_test,
            split_train_test_with_seed,
        };
    }

    /// Classifier-backed sentiment analyzer (`SentimentAnalyzer`).
    pub mod sentiment_analyzer {
        pub use nltk_resf_nlp::sentiment::sentiment_analyzer::{
            SentimentAnalyzer, SentimentFeatureExtractor,
        };
    }
}

/// Word Sense Disambiguation (WSD) using the stateless 3-tier Lesk (1986) algorithm.
pub mod wsd {
    // DD:DQ-119 — Explicitly re-export layer-4 wsd 3-tier stateless Lesk functions.
    pub use nltk_resf_nlp::wsd::{lesk, lesk_with, lesk_with_finder};
}

/// Statistical machine translation alignment structures, `IBMModel1`–`IBMModel5`,
/// `StackDecoder`, alignment error rate (`translate::metrics`), and evaluation metrics
/// (`bleu_score`, `nist_score`, `chrf_score`, `meteor_score`, `gleu_score`, `ribes_score`, `gale_church`).
pub mod translate {
    // DD:DQ-116 — Isolate translate::metrics under nltk::translate::metrics to prevent Issue #4044 nltk::metrics shadowing.
    // DD:DQ-119 — Explicitly re-export layer-4 translate module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::limits::{
        DEFAULT_MAX_ALIGNMENT_SENT_LEN, DEFAULT_MAX_DECODER_STACK_SIZE, DEFAULT_MAX_PHRASE_LEN,
        DEFAULT_MAX_TRANSLATE_NGRAMS, NlpLimits,
    };
    pub use nltk_resf_nlp::translate::meteor_score::meteor_score;
    pub use nltk_resf_nlp::translate::{
        AlignedSent, Alignment, BleuSmoothing, DEFAULT_BLEU_SMOOTH_ALPHA,
        DEFAULT_BLEU_SMOOTH_EPSILON, DEFAULT_BLEU_SMOOTH_K, DEFAULT_BLEU_WEIGHTS,
        DEFAULT_CHRF_BETA, DEFAULT_CHRF_EPSILON, DEFAULT_CHRF_MAX_LEN, DEFAULT_CHRF_MIN_LEN,
        DEFAULT_DISTORTION_FACTOR, DEFAULT_GLEU_MAX_LEN, DEFAULT_GLEU_MIN_LEN,
        DEFAULT_IBM_ITERATIONS, DEFAULT_LM_FLOOR_LOG_PROB, DEFAULT_METEOR_ALPHA,
        DEFAULT_METEOR_BETA, DEFAULT_METEOR_GAMMA, DEFAULT_NIST_ORDER, DEFAULT_RIBES_ALPHA,
        DEFAULT_RIBES_BETA, DEFAULT_STACK_SIZE, ExtractedPhrase, IBM_MIN_PROB,
        IBM5_MIN_SCORE_FACTOR, IBMModel, IBMModel1, IBMModel2, IBMModel3, IBMModel4, IBMModel5,
        IbmTrainConfig, LanguageIndependent, MapLanguageModel, MeteorAlignResult, MeteorOptions,
        NgramPhraseLanguageModel, PhraseLanguageModel, PhraseTable, PhraseTableEntry,
        PrecisionFraction, StackDecoder, StackDecoderConfig, align_blocks,
        align_blocks_with_limits, align_log_prob, align_texts, align_words, alignment_error_rate,
        brevity_penalty, chrf_precision_recall_fscore_support,
        chrf_precision_recall_fscore_support_with_limits, closest_ref_length, corpus_bleu,
        corpus_bleu_with_smoothing_fn, corpus_chrf, corpus_gleu, corpus_gleu_with_limits,
        corpus_nist, corpus_nist_with_limits, corpus_ribes, erfcc, exact_match,
        find_increasing_sequences, kendall_tau, longest_target_sentence_length, modified_precision,
        modified_precision_with_limits, nist_length_penalty, norm_cdf, norm_logsf,
        phrase_extraction, phrase_extraction_with_limits, position_of_ngram, sentence_bleu,
        sentence_bleu_with_smoothing_fn, sentence_chrf, sentence_gleu, sentence_nist,
        sentence_ribes, sentence_ribes_with_limits, single_meteor_score, spearman_rho, stem_match,
        trace, word_rank_alignment, word_rank_alignment_with_limits, wordnetsyn_match,
    };

    /// Core alignment structures (`Alignment`, `AlignedSent`, `PhraseTable`, `PhraseTableEntry`).
    pub mod api {
        pub use nltk_resf_nlp::translate::api::{
            AlignedSent, Alignment, PhraseTable, PhraseTableEntry,
        };
    }

    /// Alignment-consistent phrase pair extraction (`phrase_extraction`).
    pub mod phrase_based {
        pub use nltk_resf_nlp::translate::phrase_based::{
            ExtractedPhrase, phrase_extraction, phrase_extraction_with_limits,
        };
    }

    /// Shared IBM model core (`IBMModel`, `IbmTrainConfig`, `IBM_MIN_PROB`).
    pub mod ibm_model {
        pub use nltk_resf_nlp::translate::ibm_model::{
            DEFAULT_IBM_ITERATIONS, IBM_MIN_PROB, IBMModel, IbmTrainConfig,
            longest_target_sentence_length,
        };
    }

    /// IBM Model 1 lexical translation model (`IBMModel1`).
    pub mod ibm1 {
        pub use nltk_resf_nlp::translate::ibm1::IBMModel1;
    }

    /// IBM Model 2 positional alignment model (`IBMModel2`).
    pub mod ibm2 {
        pub use nltk_resf_nlp::translate::ibm2::IBMModel2;
    }

    /// IBM Model 3 fertility and distortion alignment model (`IBMModel3`).
    pub mod ibm3 {
        pub use nltk_resf_nlp::translate::ibm3::IBMModel3;
    }

    /// IBM Model 4 class-based relative-distortion alignment model (`IBMModel4`).
    pub mod ibm4 {
        pub use nltk_resf_nlp::translate::ibm4::IBMModel4;
    }

    /// IBM Model 5 vacancy-tracking alignment model (`IBMModel5`).
    pub mod ibm5 {
        pub use nltk_resf_nlp::translate::ibm5::{IBM5_MIN_SCORE_FACTOR, IBMModel5};
    }

    /// Phrase-based stack decoder (`StackDecoder`, `PhraseLanguageModel`).
    pub mod stack_decoder {
        pub use nltk_resf_nlp::translate::stack_decoder::{
            DEFAULT_DISTORTION_FACTOR, DEFAULT_LM_FLOOR_LOG_PROB, DEFAULT_STACK_SIZE,
            MapLanguageModel, NgramPhraseLanguageModel, PhraseLanguageModel, StackDecoder,
            StackDecoderConfig,
        };
    }

    /// Alignment evaluation metrics (`alignment_error_rate`), strictly isolated from `nltk_resf::metrics`.
    pub mod metrics {
        pub use nltk_resf_nlp::translate::metrics::alignment_error_rate;
    }

    /// BLEU score (`sentence_bleu`, `corpus_bleu`, `BleuSmoothing`).
    pub mod bleu_score {
        pub use nltk_resf_nlp::translate::bleu_score::{
            BleuSmoothing, DEFAULT_BLEU_SMOOTH_ALPHA, DEFAULT_BLEU_SMOOTH_EPSILON,
            DEFAULT_BLEU_SMOOTH_K, DEFAULT_BLEU_WEIGHTS, PrecisionFraction, brevity_penalty,
            closest_ref_length, corpus_bleu, corpus_bleu_with_smoothing_fn, modified_precision,
            modified_precision_with_limits, sentence_bleu, sentence_bleu_with_smoothing_fn,
        };
    }

    /// NIST score (`sentence_nist`, `corpus_nist`, `nist_length_penalty`).
    pub mod nist_score {
        pub use nltk_resf_nlp::translate::nist_score::{
            DEFAULT_NIST_ORDER, corpus_nist, corpus_nist_with_limits, nist_length_penalty,
            sentence_nist,
        };
    }

    /// chrF character n-gram F-score (`sentence_chrf`, `corpus_chrf`).
    pub mod chrf_score {
        pub use nltk_resf_nlp::translate::chrf_score::{
            DEFAULT_CHRF_BETA, DEFAULT_CHRF_EPSILON, DEFAULT_CHRF_MAX_LEN, DEFAULT_CHRF_MIN_LEN,
            chrf_precision_recall_fscore_support, chrf_precision_recall_fscore_support_with_limits,
            corpus_chrf, sentence_chrf,
        };
    }

    /// Stateless METEOR score (`single_meteor_score`, `meteor_score`, `MeteorOptions`).
    pub mod meteor_score {
        pub use nltk_resf_nlp::translate::meteor_score::{
            DEFAULT_METEOR_ALPHA, DEFAULT_METEOR_BETA, DEFAULT_METEOR_GAMMA, MeteorAlignResult,
            MeteorOptions, align_words, exact_match, meteor_score, single_meteor_score, stem_match,
            wordnetsyn_match,
        };
    }

    /// Google-BLEU (GLEU) score (`sentence_gleu`, `corpus_gleu`).
    pub mod gleu_score {
        pub use nltk_resf_nlp::translate::gleu_score::{
            DEFAULT_GLEU_MAX_LEN, DEFAULT_GLEU_MIN_LEN, corpus_gleu, corpus_gleu_with_limits,
            sentence_gleu,
        };
    }

    /// RIBES rank-based translation metric (`sentence_ribes`, `corpus_ribes`, `word_rank_alignment`).
    pub mod ribes_score {
        pub use nltk_resf_nlp::translate::ribes_score::{
            DEFAULT_RIBES_ALPHA, DEFAULT_RIBES_BETA, corpus_ribes, find_increasing_sequences,
            kendall_tau, position_of_ngram, sentence_ribes, sentence_ribes_with_limits,
            spearman_rho, word_rank_alignment, word_rank_alignment_with_limits,
        };
    }

    /// Gale-Church (1993) length-based sentence aligner (`align_blocks`, `align_texts`, `trace`).
    pub mod gale_church {
        pub use nltk_resf_nlp::translate::gale_church::{
            LanguageIndependent, align_blocks, align_blocks_with_limits, align_log_prob,
            align_texts, erfcc, norm_cdf, norm_logsf, trace,
        };
    }
}

/// Text exploration, concordancing, distributional context indexing, token regex search,
/// trigram text generation, and TF-IDF collection scoring (GUI plotting excluded).
pub mod text {
    // DD:DQ-119 — Explicitly re-export layer-4 text module symbols without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_nlp::limits::{DEFAULT_MAX_CONCORDANCE_TOKENS, NlpLimits};
    pub use nltk_resf_nlp::text::{
        ConcordanceIndex, ConcordanceLine, ContextIndex, DEFAULT_CONCORDANCE_LINES,
        DEFAULT_CONCORDANCE_WIDTH, DEFAULT_TEXT_COLLOCATION_WINDOW, DEFAULT_TEXT_CONCORDANCE_WIDTH,
        DEFAULT_TEXT_GENERATE_LENGTH, DEFAULT_TEXT_GENERATE_SEED, DEFAULT_TEXT_TOP_N,
        DEFAULT_TOKENWRAP_WIDTH, Text, TextCollection, TokenSearcher,
    };
}

/// Shallow chunking (`ChunkParserI`, `RegexpParser`, `ChunkScore`, `chunk::util`,
/// non-pickle `NEChunkParser`, and stateless 3-tier `ne_chunk` / `ne_chunk_sents`).
pub mod chunk {
    // DD:DQ-128 — Explicitly re-export layer-5 chunk module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_parse::chunk::{
        BINARY_NE_RESOURCE_DIR, CHUNK_TAG_CHAR, ChunkNode, ChunkParserI, ChunkScore, ChunkString,
        ChunkTree, DEFAULT_CHUNK_F_ALPHA, DEFAULT_CHUNK_LABEL, DEFAULT_CHUNK_LABEL_PATTERN,
        DEFAULT_CHUNK_LOOP, DEFAULT_CHUNK_ROOT_LABEL, DEFAULT_CONLL_CHUNK_TYPES,
        DEFAULT_ROOT_LABEL, DEFAULT_TAGSTR_CHUNK_LABEL, DEFAULT_TAGSTR_SEP, IeerDocument,
        IeerResult, MULTICLASS_NE_RESOURCE_DIR, MaxentNeChunker, NEChunkParser,
        NEChunkParserTagger, RegexpChunkParser, RegexpChunkRule, RegexpParser,
        WORDS_EN_BASIC_RESOURCE, accuracy, conllstr2tree, conlltags2tree, conlltags2tree_opt,
        from_corpus_chunk_tree, ieerstr2tree, ne_chunk, ne_chunk_sents, ne_chunk_sents_with,
        ne_chunk_sents_with_finder, ne_chunk_with, ne_chunk_with_finder, shape, simplify_pos,
        tag_pattern2re_pattern, tag_pattern2re_pattern_with_limits, tagstr2tree,
        to_corpus_chunk_tree, tree2conllstr, tree2conlltags,
    };
    pub use nltk_resf_parse::limits::{DEFAULT_MAX_CHUNK_LOOPS, DEFAULT_MAX_TOKENS, ParseLimits};

    /// Core chunking trait (`ChunkParserI`) and `ChunkTree`/`ChunkNode` aliases.
    pub mod api {
        pub use nltk_resf_parse::chunk::api::{ChunkNode, ChunkParserI, ChunkTree};
    }

    /// Linear-time `BoundedRegex` chunking (`ChunkString`, `RegexpChunkRule`, `RegexpParser`).
    pub mod regexp {
        pub use nltk_resf_parse::chunk::regexp::{
            CHUNK_TAG_CHAR, ChunkString, DEFAULT_CHUNK_LABEL, DEFAULT_CHUNK_LOOP,
            DEFAULT_ROOT_LABEL, RegexpChunkParser, RegexpChunkRule, RegexpParser,
            tag_pattern2re_pattern, tag_pattern2re_pattern_with_limits,
        };
    }

    /// Deterministic `ChunkScore`, `accuracy`, CoNLL/IEER/tagstr converters, and corpus bridge.
    pub mod util {
        pub use nltk_resf_parse::chunk::util::{
            ChunkScore, DEFAULT_CHUNK_F_ALPHA, DEFAULT_CHUNK_LABEL_PATTERN,
            DEFAULT_CHUNK_ROOT_LABEL, DEFAULT_CONLL_CHUNK_TYPES, DEFAULT_TAGSTR_CHUNK_LABEL,
            DEFAULT_TAGSTR_SEP, IeerDocument, IeerResult, accuracy, conllstr2tree, conlltags2tree,
            conlltags2tree_opt, from_corpus_chunk_tree, ieerstr2tree, tagstr2tree,
            to_corpus_chunk_tree, tree2conllstr, tree2conlltags,
        };
    }

    /// Non-pickle Maxent named-entity chunker (`NEChunkParser`, `NEChunkParserTagger`, `ne_chunk*`).
    pub mod named_entity {
        pub use nltk_resf_parse::chunk::named_entity::{
            BINARY_NE_RESOURCE_DIR, MULTICLASS_NE_RESOURCE_DIR, MaxentNeChunker, NEChunkParser,
            NEChunkParserTagger, WORDS_EN_BASIC_RESOURCE, ne_chunk, ne_chunk_sents,
            ne_chunk_sents_with, ne_chunk_sents_with_finder, ne_chunk_with, ne_chunk_with_finder,
            shape, simplify_pos,
        };
    }
}

/// Combinatory Categorial Grammar (`CcgCategory`, `Direction`, combinators, `CCGLexicon`,
/// `CCGChartParser`, lambda-calculus semantic composition, and `format_ccg_derivation`).
pub mod ccg {
    // DD:DQ-136 — Explicitly re-export layer-5 ccg module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_parse::ccg::{
        ApplicationRuleSet, CCGChart, CCGChartParser, CCGEdge, CCGLeafEdge, CCGLexicon,
        CcgCategory, CcgChartEdge, CcgRuleKind, CcgSubst, CcgTree, CcgTreeLabel,
        CompositionRuleSet, DEFAULT_MAX_CCG_CAT_LEN, DefaultRuleSet, Direction,
        SubstitutionRuleSet, Token, TypeRaiseRuleSet, ccg_tree_to_string_tree,
        format_ccg_derivation, parse_category,
    };
    pub use nltk_resf_parse::limits::{DEFAULT_MAX_CCG_CAT_DEPTH, ParseLimits};

    /// CCG categories (`CcgCategory`, `Direction`, `CcgSubst`).
    pub mod api {
        pub use nltk_resf_parse::ccg::api::{CcgCategory, CcgSubst, Direction};
    }

    /// CCG combinator rules (`CcgRuleKind`) and standard English rule-set presets.
    pub mod combinator {
        pub use nltk_resf_parse::ccg::combinator::{
            ApplicationRuleSet, CcgRuleKind, CompositionRuleSet, DefaultRuleSet,
            SubstitutionRuleSet, TypeRaiseRuleSet,
        };
    }

    /// Deterministic linear-time CCG lexicon parser (`CCGLexicon`, `Token`, `parse_category`).
    pub mod lexicon {
        pub use nltk_resf_parse::ccg::lexicon::{
            CCGLexicon, DEFAULT_MAX_CCG_CAT_LEN, Token, parse_category,
        };
    }

    /// CYK CCG chart parser (`CCGChart`, `CCGChartParser`, `CcgTree`, `format_ccg_derivation`).
    pub mod chart {
        pub use nltk_resf_parse::ccg::chart::{
            CCGChart, CCGChartParser, CCGEdge, CCGLeafEdge, CcgChartEdge, CcgTree, CcgTreeLabel,
            ccg_tree_to_string_tree, format_ccg_derivation,
        };
    }
}

/// Pure safe Rust TGrep2 tree-pattern search engine over `ParentedView` and `BoundedRegex`.
pub mod tgrep {
    // DD:DQ-136 — Explicitly re-export layer-5 tgrep module without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_parse::limits::{
        DEFAULT_MAX_TGREP_DEPTH, DEFAULT_MAX_TGREP_PATTERN_LEN, ParseLimits,
    };
    pub use nltk_resf_parse::tgrep::{
        TgrepMatch, TgrepNode, TgrepPattern, tgrep_compile, tgrep_compile_with_limits, tgrep_nodes,
        tgrep_nodes_with_limits, tgrep_positions, tgrep_positions_with_limits, tgrep_tokenize,
        tgrep_tokenize_with_limits,
    };
}

/// First-order automated theorem provers (`TableauProver`, `ResolutionProver`), discourse
/// reasoning (`DiscourseTester`), and nonmonotonic prover decorators.
pub mod inference {
    // DD:DQ-148 — Explicitly re-export layer-6 inference module and submodules without wildcards.
    // DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
    pub use nltk_resf_semantics::inference::{
        ANSWER_KEY, Agenda, Categories, CfgReadingCommand, Clause, ClosedDomainProver,
        ClosedWorldProver, Context, DepParseFn, DiscourseTester, DrtGlueReadingCommand,
        ModelBuilder, ProofResult, Prover, Reading, ReadingCommand, ResolutionBindings,
        ResolutionProver, TableauProver, UniqueNamesProver, clausify, decorate_clauses, get_domain,
        load_fol, most_general_unification,
    };
    pub use nltk_resf_semantics::limits::{
        DEFAULT_MAX_AGENDA_SIZE, DEFAULT_MAX_CLAUSES, DEFAULT_MAX_PROVER_DEPTH,
        DEFAULT_MAX_PROVER_STEPS, SemanticsLimits,
    };

    /// Core theorem prover and model builder traits (`Prover`, `ModelBuilder`, `ProofResult`).
    pub mod api {
        pub use nltk_resf_semantics::inference::api::{ModelBuilder, ProofResult, Prover};
    }

    /// First-order semantic tableau prover (`TableauProver`, `Categories`, `Agenda`, `Context`).
    pub mod tableau {
        pub use nltk_resf_semantics::inference::tableau::{
            Agenda, Categories, Context, TableauProver,
        };
    }

    /// First-order binary resolution prover (`ResolutionProver`, `Clause`, `clausify`, MGU).
    pub mod resolution {
        pub use nltk_resf_semantics::inference::resolution::{
            ANSWER_KEY, Clause, ResolutionBindings, ResolutionProver, clausify, decorate_clauses,
            most_general_unification,
        };
    }

    /// Stateless discourse consistency and informativeness analyzer (`DiscourseTester`, `ReadingCommand`).
    pub mod discourse {
        pub use nltk_resf_semantics::inference::discourse::{
            CfgReadingCommand, DepParseFn, DiscourseTester, DrtGlueReadingCommand, Reading,
            ReadingCommand, load_fol,
        };
    }

    /// Nonmonotonic reasoning decorators (`ClosedDomainProver`, `UniqueNamesProver`, `ClosedWorldProver`).
    pub mod nonmonotonic {
        pub use nltk_resf_semantics::inference::nonmonotonic::{
            ClosedDomainProver, ClosedWorldProver, UniqueNamesProver, get_domain,
        };
    }
}
