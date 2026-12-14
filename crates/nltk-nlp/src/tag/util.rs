//! Tagging utility helpers (`str2tuple`, `tuple2str`, `untag`).

// DD:DQ-104 — Reuse nltk-corpus str2tuple and tuple2str without duplicating logic.
pub use nltk_resf_corpus::reader::tagged::{str2tuple, tuple2str};

/// Strip tags from a tagged sentence, returning owned word strings.
// DD:DQ-104 — Provide untag helper matching nltk.tag.util.untag.
pub fn untag(tagged_sentence: &[(String, Option<String>)]) -> Vec<String> {
    tagged_sentence
        .iter()
        .map(|(word, _)| word.clone())
        .collect()
}

/// Strip tags from a tagged sentence, returning borrowed `&str` word slices.
pub fn untag_refs(tagged_sentence: &[(String, Option<String>)]) -> Vec<&str> {
    tagged_sentence
        .iter()
        .map(|(word, _)| word.as_str())
        .collect()
}
