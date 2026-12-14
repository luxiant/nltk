//! IBM Model 1 lexical translation alignment model (Brown et al., 1993).

use std::collections::BTreeMap;

use nltk_resf_infra::Result;

use crate::translate::api::{AlignedSent, Alignment};
use crate::translate::ibm_model::{Counts, IBM_MIN_PROB, IBMModel, IbmTrainConfig};

// DD:DQ-115 — Implement deterministic pure-Rust IBMModel1 with EM training and alignment.
/// IBM Model 1 lexical translation model ignoring word order.
#[derive(Debug, Clone)]
pub struct IBMModel1 {
    model: IBMModel,
}

impl IBMModel1 {
    /// Train an [`IBMModel1`] on `corpus` for `iterations` EM steps using default [`crate::limits::NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn train(corpus: &mut [AlignedSent], iterations: usize) -> Result<Self> {
        Self::train_with_config(corpus, &IbmTrainConfig::new(iterations))
    }

    /// Train an [`IBMModel1`] on `corpus` using an explicit [`IbmTrainConfig`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn train_with_config(corpus: &mut [AlignedSent], config: &IbmTrainConfig) -> Result<Self> {
        config.validate_corpus(corpus)?;
        let mut model = IBMModel::new(corpus);
        Self::set_uniform_probabilities(&mut model);
        let mut ibm1 = Self { model };
        for _ in 0..config.iterations {
            ibm1.train_step(corpus);
        }
        ibm1.align_all(corpus)?;
        Ok(ibm1)
    }

    /// Borrow the underlying [`IBMModel`] tables.
    #[must_use]
    pub fn model(&self) -> &IBMModel {
        &self.model
    }

    /// Consume and return the underlying [`IBMModel`] tables.
    #[must_use]
    pub fn into_model(self) -> IBMModel {
        self.model
    }

    /// Return the lexical translation table `t(target | source)`.
    #[must_use]
    pub fn translation_table(&self) -> &BTreeMap<String, BTreeMap<Option<String>, f64>> {
        &self.model.translation_table
    }

    /// Look up `t(target | source)`, returning [`IBM_MIN_PROB`] for unseen pairs.
    #[must_use]
    pub fn prob(&self, target: &str, source: Option<&str>) -> f64 {
        self.model.translation_prob(target, source)
    }

    fn set_uniform_probabilities(model: &mut IBMModel) {
        if model.trg_vocab.is_empty() {
            return;
        }
        let initial_prob = 1.0 / (model.trg_vocab.len() as f64);
        for t in &model.trg_vocab {
            let mut inner = BTreeMap::new();
            for s in &model.src_vocab {
                inner.insert(s.clone(), initial_prob);
            }
            model.translation_table.insert(t.clone(), inner);
        }
    }

    fn train_step(&mut self, corpus: &[AlignedSent]) {
        let mut counts = Counts::default();
        for sent in corpus {
            let mut src_sentence: Vec<Option<&str>> = Vec::with_capacity(sent.mots().len() + 1);
            src_sentence.push(None);
            for w in sent.mots() {
                src_sentence.push(Some(w.as_str()));
            }
            let trg_sentence = sent.words();

            let mut total_count: BTreeMap<&str, f64> = BTreeMap::new();
            for t in trg_sentence {
                let entry = total_count.entry(t.as_str()).or_insert(0.0);
                for &s in &src_sentence {
                    *entry += self.model.translation_prob(t, s);
                }
            }

            for t in trg_sentence {
                let denom = total_count.get(t.as_str()).copied().unwrap_or(0.0);
                if denom <= 0.0 {
                    continue;
                }
                for &s in &src_sentence {
                    let count = self.model.translation_prob(t, s);
                    let normalized = count / denom;
                    counts.update_lexical_translation_direct(normalized, s, t);
                }
            }
        }
        self.model
            .maximize_lexical_translation_probabilities(&counts);
    }

    /// Align all sentences in `corpus` in place.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn align_all(&self, corpus: &mut [AlignedSent]) -> Result<()> {
        for sent in corpus {
            self.align(sent)?;
        }
        Ok(())
    }

    /// Compute and store the best Model 1 word alignment on `sentence_pair`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn align(&self, sentence_pair: &mut AlignedSent) -> Result<()> {
        let mut best_alignment = Vec::with_capacity(sentence_pair.words().len());
        for (j, trg_word) in sentence_pair.words().iter().enumerate() {
            let mut best_prob = self
                .model
                .translation_prob(trg_word, None)
                .max(IBM_MIN_PROB);
            let mut best_point: Option<usize> = None;
            for (i, src_word) in sentence_pair.mots().iter().enumerate() {
                let align_prob = self
                    .model
                    .translation_prob(trg_word, Some(src_word.as_str()));
                if align_prob >= best_prob {
                    best_prob = align_prob;
                    best_point = Some(i);
                }
            }
            best_alignment.push((j, best_point));
        }
        sentence_pair.set_alignment(Alignment::new(best_alignment))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ibm1_matches_nltk_doctest_golden_values() {
        let mut bitext = vec![
            AlignedSent::from_slices(
                &["klein", "ist", "das", "haus"],
                &["the", "house", "is", "small"],
            ),
            AlignedSent::from_slices(
                &["das", "haus", "ist", "ja", "groß"],
                &["the", "house", "is", "big"],
            ),
            AlignedSent::from_slices(
                &["das", "buch", "ist", "ja", "klein"],
                &["the", "book", "is", "small"],
            ),
            AlignedSent::from_slices(&["das", "haus"], &["the", "house"]),
            AlignedSent::from_slices(&["das", "buch"], &["the", "book"]),
            AlignedSent::from_slices(&["ein", "buch"], &["a", "book"]),
        ];
        let ibm1 = IBMModel1::train(&mut bitext, 5).unwrap();
        assert!((ibm1.prob("buch", Some("book")) - 0.889).abs() < 1e-3);
        assert!((ibm1.prob("das", Some("book")) - 0.062).abs() < 1e-3);
        assert!((ibm1.prob("buch", None) - 0.113).abs() < 1e-3);
        assert!((ibm1.prob("ja", None) - 0.073).abs() < 1e-3);
        assert_eq!(
            bitext[2].alignment(),
            &Alignment::from_pairs([(0, 0), (1, 1), (2, 2), (3, 2), (4, 3)])
        );
    }
}
