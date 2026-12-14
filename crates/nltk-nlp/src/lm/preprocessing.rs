//! Language-model sequence padding and everygram pipeline helpers reusing `nltk_resf_infra::util`.

use nltk_resf_infra::util::{everygrams, pad_sequence_with};
use nltk_resf_infra::{NltkError, Result};

/// Default start-of-sentence padding token (`"<s>"`).
pub const DEFAULT_LEFT_PAD_SYMBOL: &str = "<s>";

/// Default end-of-sentence padding token (`"</s>"`).
pub const DEFAULT_RIGHT_PAD_SYMBOL: &str = "</s>";

// DD:DQ-98 — Reuse layer-0 nltk_infra::util::pad_sequence_with for pad_both_ends.
/// Pad both ends of `sentence` with `"<s>"` and `"</s>"` for an n-gram model of order `n`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn pad_both_ends<S: AsRef<str>>(sentence: &[S], n: usize) -> Result<Vec<String>> {
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "n-gram order must be at least 1",
        ));
    }
    let owned: Vec<String> = sentence.iter().map(|s| s.as_ref().to_owned()).collect();
    Ok(pad_sequence_with(
        owned,
        n,
        Some(DEFAULT_LEFT_PAD_SYMBOL.to_owned()),
        Some(DEFAULT_RIGHT_PAD_SYMBOL.to_owned()),
    )?
    .collect())
}

// DD:DQ-98 — Reuse layer-0 nltk_infra::util::everygrams for padded_everygrams.
/// Pad `sentence` on both ends for `order` and extract all n-grams of length `1..=order`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn padded_everygrams<S: AsRef<str>>(order: usize, sentence: &[S]) -> Result<Vec<Vec<String>>> {
    let padded = pad_both_ends(sentence, order)?;
    Ok(everygrams(padded, 1, Some(order))?.collect())
}

/// Sequence of sentences where each sentence is a sequence of n-gram token vectors.
pub type NgramSentences = Vec<Vec<Vec<String>>>;

// DD:DQ-98 — Provide padded_everygram_pipeline returning training n-grams and flat vocab tokens.
/// Preprocess a corpus of sentences into `(ngram_sentences, flat_vocabulary_tokens)` for `order`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn padded_everygram_pipeline<S: AsRef<str>>(
    order: usize,
    text: &[Vec<S>],
) -> Result<(NgramSentences, Vec<String>)> {
    if order == 0 {
        return Err(NltkError::invalid_argument(
            "order",
            "n-gram order must be at least 1",
        ));
    }
    let mut train_ngrams = Vec::with_capacity(text.len());
    let mut vocab_tokens = Vec::new();
    for sent in text {
        let padded = pad_both_ends(sent, order)?;
        let ngrams: Vec<Vec<String>> = everygrams(padded.clone(), 1, Some(order))?.collect();
        train_ngrams.push(ngrams);
        vocab_tokens.extend(padded);
    }
    Ok((train_ngrams, vocab_tokens))
}
