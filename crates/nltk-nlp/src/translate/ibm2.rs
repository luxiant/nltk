//! IBM Model 2 lexical + positional alignment model (Brown et al., 1993).

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::Result;

use crate::translate::api::{AlignedSent, Alignment};
use crate::translate::ibm_model::{Counts, IBM_MIN_PROB, IBMModel, IbmTrainConfig};
use crate::translate::ibm1::IBMModel1;

#[derive(Debug, Default)]
struct Model2Counts {
    base: Counts,
    alignment: BTreeMap<(usize, usize, usize, usize), f64>,
    alignment_for_any_i: BTreeMap<(usize, usize, usize), f64>,
}

// DD:DQ-115 — Implement deterministic pure-Rust IBMModel2 seeded from IBMModel1.
/// IBM Model 2 lexical translation and absolute-position alignment model.
#[derive(Debug, Clone)]
pub struct IBMModel2 {
    model: IBMModel,
}

impl IBMModel2 {
    /// Train an [`IBMModel2`] on `corpus` for `iterations` EM steps (seeding Model 1 with `2 * iterations`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn train(corpus: &mut [AlignedSent], iterations: usize) -> Result<Self> {
        Self::train_with_config(corpus, &IbmTrainConfig::new(iterations))
    }

    /// Train an [`IBMModel2`] on `corpus` using an explicit [`IbmTrainConfig`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn train_with_config(corpus: &mut [AlignedSent], config: &IbmTrainConfig) -> Result<Self> {
        config.validate_corpus(corpus)?;
        let model1_iters = config
            .iterations
            .saturating_mul(2)
            .min(config.limits.max_iterations);
        let ibm1 = IBMModel1::train_with_config(
            corpus,
            &IbmTrainConfig::new(model1_iters).with_limits(config.limits),
        )?;
        let mut model = ibm1.into_model();
        Self::set_uniform_alignment_probabilities(&mut model, corpus);

        let mut ibm2 = Self { model };
        for _ in 0..config.iterations {
            ibm2.train_step(corpus);
        }
        ibm2.align_all(corpus)?;
        Ok(ibm2)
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

    /// Return the alignment table `a(i | j, l, m)` keyed by `(i, j, l, m)`.
    #[must_use]
    pub fn alignment_table(&self) -> &BTreeMap<(usize, usize, usize, usize), f64> {
        &self.model.alignment_table
    }

    /// Look up `t(target | source)`.
    #[must_use]
    pub fn prob(&self, target: &str, source: Option<&str>) -> f64 {
        self.model.translation_prob(target, source)
    }

    /// Look up `a(i | j, l, m)`.
    #[must_use]
    pub fn alignment_prob(&self, i: usize, j: usize, l: usize, m: usize) -> f64 {
        self.model.alignment_prob(i, j, l, m)
    }

    fn set_uniform_alignment_probabilities(model: &mut IBMModel, corpus: &[AlignedSent]) {
        let mut seen = BTreeSet::new();
        for sent in corpus {
            let l = sent.mots().len();
            let m = sent.words().len();
            if seen.insert((l, m)) {
                let initial_prob = 1.0 / ((l + 1) as f64);
                for i in 0..=l {
                    for j in 1..=m {
                        model.alignment_table.insert((i, j, l, m), initial_prob);
                    }
                }
            }
        }
    }

    fn train_step(&mut self, corpus: &[AlignedSent]) {
        let mut counts = Model2Counts::default();
        for sent in corpus {
            let l = sent.mots().len();
            let m = sent.words().len();
            let mut src_sentence: Vec<Option<&str>> = Vec::with_capacity(l + 1);
            src_sentence.push(None);
            for w in sent.mots() {
                src_sentence.push(Some(w.as_str()));
            }
            let trg_sentence = sent.words();

            let mut total_count: BTreeMap<&str, f64> = BTreeMap::new();
            for j in 1..=m {
                let t = trg_sentence[j - 1].as_str();
                let entry = total_count.entry(t).or_insert(0.0);
                for (i, &s) in src_sentence.iter().enumerate() {
                    *entry +=
                        self.model.translation_prob(t, s) * self.model.alignment_prob(i, j, l, m);
                }
            }

            for j in 1..=m {
                let t = trg_sentence[j - 1].as_str();
                let denom = total_count.get(t).copied().unwrap_or(0.0);
                if denom <= 0.0 {
                    continue;
                }
                for (i, &s) in src_sentence.iter().enumerate() {
                    let count =
                        self.model.translation_prob(t, s) * self.model.alignment_prob(i, j, l, m);
                    let normalized = count / denom;
                    counts
                        .base
                        .update_lexical_translation_direct(normalized, s, t);
                    *counts.alignment.entry((i, j, l, m)).or_insert(0.0) += normalized;
                    *counts.alignment_for_any_i.entry((j, l, m)).or_insert(0.0) += normalized;
                }
            }
        }

        self.model
            .maximize_lexical_translation_probabilities(&counts.base);
        for (&(i, j, l, m), &num) in &counts.alignment {
            let denom = counts
                .alignment_for_any_i
                .get(&(j, l, m))
                .copied()
                .unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.model
                .alignment_table
                .insert((i, j, l, m), estimate.max(IBM_MIN_PROB));
        }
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

    /// Compute and store the best Model 2 word alignment on `sentence_pair`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn align(&self, sentence_pair: &mut AlignedSent) -> Result<()> {
        let l = sentence_pair.mots().len();
        let m = sentence_pair.words().len();
        let mut best_alignment = Vec::with_capacity(m);
        for (j, trg_word) in sentence_pair.words().iter().enumerate() {
            let mut best_prob = (self.model.translation_prob(trg_word, None)
                * self.model.alignment_prob(0, j + 1, l, m))
            .max(IBM_MIN_PROB);
            let mut best_point: Option<usize> = None;
            for (i, src_word) in sentence_pair.mots().iter().enumerate() {
                let align_prob = self
                    .model
                    .translation_prob(trg_word, Some(src_word.as_str()))
                    * self.model.alignment_prob(i + 1, j + 1, l, m);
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
    fn ibm2_matches_nltk_doctest_golden_values() {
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
        let ibm2 = IBMModel2::train(&mut bitext, 5).unwrap();
        assert!((ibm2.prob("buch", Some("book")) - 1.0).abs() < 1e-3);
        assert!(ibm2.prob("das", Some("book")) < 1e-3);
        assert!((ibm2.alignment_prob(1, 1, 2, 2) - 0.939).abs() < 1e-3);
        assert!(ibm2.alignment_prob(1, 2, 2, 2) < 1e-3);
        assert!((ibm2.alignment_prob(2, 2, 4, 5) - 1.0).abs() < 1e-3);
        assert_eq!(
            bitext[2].alignment(),
            &Alignment::from_pairs([(0, 0), (1, 1), (2, 2), (3, 2), (4, 3)])
        );
    }
}
