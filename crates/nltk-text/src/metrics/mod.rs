//! Evaluation metrics for strings, classification, inter-annotator agreement,
//! text segmentation, rank correlation, stemmer quality, and N-gram association.

pub mod agreement;
pub mod association;
pub mod confusionmatrix;
pub mod distance;
pub mod paice;
pub mod scores;
pub mod segmentation;
pub mod spearman;

#[cfg(test)]
mod tests;

pub use agreement::{Annotation, AnnotationTask, MAX_AGREEMENT_LABELS};
pub use association::{
    BigramAssocMeasures, BigramContingency, BigramMeasure, DEFAULT_MI_LIKE_POWER,
    QuadgramAssocMeasures, QuadgramContingency, QuadgramMeasure, SMALL, TrigramAssocMeasures,
    TrigramContingency, TrigramMeasure,
};
pub use confusionmatrix::{ConfusionMatrix, EvaluateOptions, PrettyFormatOptions};
pub use distance::{
    CustomDistance, DEFAULT_MAX_EDIT_DISTANCE_LEN, EditDistanceConfig, binary_distance,
    edit_distance, edit_distance_align, edit_distance_align_with_config, edit_distance_with_config,
    fractional_presence, interval_distance, jaccard_distance, jaro_similarity,
    jaro_similarity_with_max_len, jaro_winkler_similarity, jaro_winkler_similarity_with_max_len,
    masi_distance, presence,
};
pub use paice::{Paice, get_words_from_dictionary};
pub use scores::{
    ApproxRandResult, MAX_APPROXRAND_SHUFFLES, accuracy, approxrand, f_measure, log_likelihood,
    precision, recall,
};
pub use segmentation::{MAX_GHD_INPUT_LEN, ghd, ghd_str, pk, pk_str, windowdiff, windowdiff_str};
pub use spearman::{
    DEFAULT_RANK_GAP, ranks_from_scores, ranks_from_sequence, spearman_correlation,
};
