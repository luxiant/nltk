//! Statistical machine translation models ([`IBMModel1`]–[`IBMModel5`], [`StackDecoder`]),
//! alignment structures ([`Alignment`], [`AlignedSent`], [`PhraseTable`],
//! [`phrase_extraction`]), alignment evaluation (`translate::metrics::alignment_error_rate`),
//! and translation metrics ([`bleu_score`], [`nist_score`], [`chrf_score`], [`mod@meteor_score`],
//! [`gleu_score`], [`ribes_score`], [`gale_church`]).
//!
//! Isolates alignment evaluation under [`metrics`] so the top-level facade's `metrics` module
//! is never shadowed.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::translate::bleu_score::sentence_bleu;
//! use nltk_resf_nlp::translate::chrf_score::sentence_chrf;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tokens: Vec<String> = ["the", "cat", "is", "on", "the", "mat"].iter().map(|s| (*s).to_owned()).collect();
//! assert!((sentence_bleu(&[tokens.clone()], &tokens, &[0.25; 4], None, false)? - 1.0).abs() < 1e-12);
//! assert!((sentence_chrf("the cat is on the mat", "the cat is on the mat", 1, 6, 3.0, false)? - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod bleu_score;
pub mod chrf_score;
pub mod gale_church;
pub mod gleu_score;
pub mod ibm1;
pub mod ibm2;
pub mod ibm3;
pub mod ibm4;
pub mod ibm5;
pub mod ibm_model;
pub mod meteor_score;
pub mod metrics;
pub mod nist_score;
pub mod phrase_based;
pub mod ribes_score;
pub mod stack_decoder;

pub use self::api::{AlignedSent, Alignment, PhraseTable, PhraseTableEntry};
pub use self::bleu_score::{
    BleuSmoothing, DEFAULT_BLEU_SMOOTH_ALPHA, DEFAULT_BLEU_SMOOTH_EPSILON, DEFAULT_BLEU_SMOOTH_K,
    DEFAULT_BLEU_WEIGHTS, PrecisionFraction, brevity_penalty, closest_ref_length, corpus_bleu,
    corpus_bleu_with_smoothing_fn, modified_precision, modified_precision_with_limits,
    sentence_bleu, sentence_bleu_with_smoothing_fn,
};
pub use self::chrf_score::{
    DEFAULT_CHRF_BETA, DEFAULT_CHRF_EPSILON, DEFAULT_CHRF_MAX_LEN, DEFAULT_CHRF_MIN_LEN,
    chrf_precision_recall_fscore_support, chrf_precision_recall_fscore_support_with_limits,
    corpus_chrf, sentence_chrf,
};
pub use self::gale_church::{
    LanguageIndependent, align_blocks, align_blocks_with_limits, align_log_prob, align_texts,
    erfcc, norm_cdf, norm_logsf, trace,
};
pub use self::gleu_score::{
    DEFAULT_GLEU_MAX_LEN, DEFAULT_GLEU_MIN_LEN, corpus_gleu, corpus_gleu_with_limits, sentence_gleu,
};
pub use self::ibm_model::{
    DEFAULT_IBM_ITERATIONS, IBM_MIN_PROB, IBMModel, IbmTrainConfig, longest_target_sentence_length,
};
pub use self::ibm1::IBMModel1;
pub use self::ibm2::IBMModel2;
pub use self::ibm3::IBMModel3;
pub use self::ibm4::IBMModel4;
pub use self::ibm5::{IBM5_MIN_SCORE_FACTOR, IBMModel5};
pub use self::meteor_score::{
    DEFAULT_METEOR_ALPHA, DEFAULT_METEOR_BETA, DEFAULT_METEOR_GAMMA, MeteorAlignResult,
    MeteorOptions, align_words, exact_match, meteor_score, single_meteor_score, stem_match,
    wordnetsyn_match,
};
pub use self::metrics::alignment_error_rate;
pub use self::nist_score::{
    DEFAULT_NIST_ORDER, corpus_nist, corpus_nist_with_limits, nist_length_penalty, sentence_nist,
};
pub use self::phrase_based::{ExtractedPhrase, phrase_extraction, phrase_extraction_with_limits};
pub use self::ribes_score::{
    DEFAULT_RIBES_ALPHA, DEFAULT_RIBES_BETA, corpus_ribes, find_increasing_sequences, kendall_tau,
    position_of_ngram, sentence_ribes, sentence_ribes_with_limits, spearman_rho,
    word_rank_alignment, word_rank_alignment_with_limits,
};
pub use self::stack_decoder::{
    DEFAULT_DISTORTION_FACTOR, DEFAULT_LM_FLOOR_LOG_PROB, DEFAULT_STACK_SIZE, MapLanguageModel,
    NgramPhraseLanguageModel, PhraseLanguageModel, StackDecoder, StackDecoderConfig,
};
