//! Context-free, probabilistic, feature-based, and dependency syntactic parsers ([`ParserI`],
//! [`ProbabilisticParserI`], [`FeatureParserI`], recursive descent, shift-reduce, chart,
//! Earley/incremental, Viterbi, [`pchart`], [`featurechart`], projective/non-projective/transition
//! dependency parsers, and stateless [`load_parser`]).
//!
//! Mirrors Python `nltk.parse` with explicit [`ParseLimits`](crate::limits::ParseLimits)
//! ceilings, non-recursive work stacks, and deterministic parse-tree ordering.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::grammar::PCFG;
//! use nltk_resf_parse::parse::{ProbabilisticParserI, ViterbiParser};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let pcfg = PCFG::from_string(
//!     "S -> NP VP [1.0]\nNP -> 'dogs' [1.0]\nVP -> 'bark' [1.0]",
//! )?;
//! let parser = ViterbiParser::new(pcfg);
//! let parses = parser.parse(&["dogs", "bark"])?;
//! assert_eq!(parses.len(), 1);
//! assert!((parses[0].prob() - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod chart;
pub mod earleychart;
pub mod featurechart;
pub mod nonprojectivedependencyparser;
pub mod pchart;
pub mod projectivedependencyparser;
pub mod recursivedescent;
pub mod shiftreduce;
pub mod transitionparser;
pub mod util;
pub mod viterbi;

pub use api::{ParserI, ProbabilisticParserI};
pub use chart::{
    BottomUpChartParser, BottomUpLeftCornerChartParser, Chart, ChartParser, ChartRuleKind,
    ChartStrategy, Edge, LeafEdge, LeftCornerChartParser, LeftCornerTable, SteppingChartParser,
    TopDownChartParser, TreeEdge,
};
pub use earleychart::{
    EarleyChartParser, IncrementalBottomUpChartParser, IncrementalBottomUpLeftCornerChartParser,
    IncrementalChartParser, IncrementalLeftCornerChartParser, IncrementalTopDownChartParser,
};
pub use featurechart::{
    FeatureBottomUpChartParser, FeatureBottomUpLeftCornerChartParser, FeatureChart,
    FeatureChartParser, FeatureChartRuleKind, FeatureChartStrategy, FeatureEarleyChartParser,
    FeatureEdge, FeatureIncrementalBottomUpChartParser,
    FeatureIncrementalBottomUpLeftCornerChartParser, FeatureIncrementalChartParser,
    FeatureIncrementalTopDownChartParser, FeatureLeftCornerChartParser, FeatureLeftCornerTable,
    FeatureParserI, FeatureTopDownChartParser, FeatureTree, FeatureTreeEdge, InstantiateVarsChart,
    feature_tree_to_string_tree, is_feature_grammar_nonempty,
};
pub use nonprojectivedependencyparser::{
    DependencyScorerI, NaiveBayesDependencyScorer, NonprojectiveDependencyParser,
    ProbabilisticNonprojectiveDependencyParser, ProbabilisticNonprojectiveParser,
};
pub use pchart::{
    BeamSearchChartParser, InsideChartParser, LongestChartParser, RandomChartParser,
    UnsortedChartParser,
};
pub use projectivedependencyparser::{
    DEFAULT_PROJECTIVE_MAX_TOKENS, ProbabilisticProjectiveDependencyParser,
    ProjectiveDependencyParser,
};
pub use recursivedescent::{RdStepOutcome, RecursiveDescentParser, SteppingRecursiveDescentParser};
pub use shiftreduce::{ShiftReduceParser, SrStepOutcome, SteppingShiftReduceParser};
pub use transitionparser::{
    AveragedPerceptronTransitionScorer, Configuration, DEFAULT_TRANSITION_EPOCHS,
    DEFAULT_TRANSITION_SEED, OracleExample, TransitionMode, TransitionOp, TransitionParser,
    TransitionScorer,
};
pub use util::{
    DEFAULT_TEST_COMMENT_CHARS, ExpectedParseResult, LoadedParser, extract_test_sentences,
    load_parser, load_parser_with_finder, load_parser_with_options, taggedsent_to_conll,
    taggedsents_to_conll,
};
pub use viterbi::ViterbiParser;
