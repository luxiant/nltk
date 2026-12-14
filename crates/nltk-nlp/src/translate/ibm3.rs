//! IBM Model 3 fertility and distortion alignment model (Brown et al., 1993).

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::Result;

use crate::translate::api::AlignedSent;
use crate::translate::ibm_model::{
    AlignmentInfo, Counts, IBM_MIN_PROB, IBMModel, IbmTrainConfig, factorial_f64,
};
use crate::translate::ibm2::IBMModel2;

const MAX_INIT_FERTILITY: usize = 10;

#[derive(Debug, Default)]
struct Model3Counts {
    base: Counts,
    distortion: BTreeMap<(usize, usize, usize, usize), f64>,
    distortion_for_any_j: BTreeMap<(usize, usize, usize), f64>,
}

// DD:DQ-115 — Implement deterministic pure-Rust IBMModel3 with fertility, distortion, hill-climbing, and pegging.
/// IBM Model 3 translation model incorporating fertility, NULL generation, and distortion.
#[derive(Debug, Clone)]
pub struct IBMModel3 {
    model: IBMModel,
    distortion_table: BTreeMap<(usize, usize, usize, usize), f64>,
}

impl IBMModel3 {
    /// Train an [`IBMModel3`] on `corpus` for `iterations` EM steps (seeded from [`IBMModel2`]).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn train(corpus: &mut [AlignedSent], iterations: usize) -> Result<Self> {
        Self::train_with_config(corpus, &IbmTrainConfig::new(iterations))
    }

    /// Train an [`IBMModel3`] on `corpus` using an explicit [`IbmTrainConfig`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn train_with_config(corpus: &mut [AlignedSent], config: &IbmTrainConfig) -> Result<Self> {
        config.validate_corpus(corpus)?;
        let ibm2 = IBMModel2::train_with_config(corpus, config)?;
        let mut ibm3 = Self {
            model: ibm2.into_model(),
            distortion_table: BTreeMap::new(),
        };
        ibm3.set_uniform_probabilities(corpus);

        for _ in 0..config.iterations {
            ibm3.train_step(corpus)?;
        }
        Ok(ibm3)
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

    /// Return the fertility table `n(phi | source)`.
    #[must_use]
    pub fn fertility_table(&self) -> &BTreeMap<(usize, Option<String>), f64> {
        &self.model.fertility_table
    }

    /// Return the distortion table `d(j | i, l, m)` keyed by `(j, i, l, m)`.
    #[must_use]
    pub fn distortion_table(&self) -> &BTreeMap<(usize, usize, usize, usize), f64> {
        &self.distortion_table
    }

    /// Return NULL generation probability `p1`.
    #[must_use]
    pub fn p1(&self) -> f64 {
        self.model.p1
    }

    /// Look up `t(target | source)`.
    #[must_use]
    pub fn prob(&self, target: &str, source: Option<&str>) -> f64 {
        self.model.translation_prob(target, source)
    }

    /// Look up `n(phi | source)`.
    #[must_use]
    pub fn fertility_prob(&self, phi: usize, source: Option<&str>) -> f64 {
        self.model.fertility_prob(phi, source)
    }

    /// Look up `d(j | i, l, m)`.
    #[must_use]
    pub fn distortion_prob(&self, j: usize, i: usize, l: usize, m: usize) -> f64 {
        self.distortion_table
            .get(&(j, i, l, m))
            .copied()
            .unwrap_or(IBM_MIN_PROB)
    }

    /// Align `sentence_pair` in place using Model 3 hill-climbing and pegging.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn align(&self, sentence_pair: &mut AlignedSent) -> Result<()> {
        let (_sampled, best) = self
            .model
            .sample_with(sentence_pair, |info| Ok(self.prob_t_a_given_s(info)))?;
        sentence_pair.set_alignment(best.zero_indexed_alignment())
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

    fn set_uniform_probabilities(&mut self, corpus: &[AlignedSent]) {
        let mut seen = BTreeSet::new();
        for sent in corpus {
            let l = sent.mots().len();
            let m = sent.words().len();
            if m > 0 && seen.insert((l, m)) {
                let initial_prob = 1.0 / (m as f64);
                for j in 1..=m {
                    for i in 0..=l {
                        self.distortion_table.insert((j, i, l, m), initial_prob);
                    }
                }
            }
        }

        // GIZA++ fertility initialization matching NLTK ibm3.py.
        let high_fert = 0.01 / ((MAX_INIT_FERTILITY - 4) as f64);
        for s in &self.model.src_vocab {
            self.model.fertility_table.insert((0, s.clone()), 0.2);
            self.model.fertility_table.insert((1, s.clone()), 0.65);
            self.model.fertility_table.insert((2, s.clone()), 0.1);
            self.model.fertility_table.insert((3, s.clone()), 0.04);
            for phi in 4..MAX_INIT_FERTILITY {
                self.model
                    .fertility_table
                    .insert((phi, s.clone()), high_fert);
            }
        }
        self.model.p1 = 0.5;
    }

    fn prob_t_a_given_s(&self, info: &AlignmentInfo) -> f64 {
        let l = info.src_sentence.len().saturating_sub(1);
        let m = info.trg_sentence.len().saturating_sub(1);
        let p1 = self.model.p1;
        let p0 = 1.0 - p1;

        let mut probability = 1.0;
        let null_fert = info.fertility_of_i(0);
        let p0_exp = (m as i32) - 2 * (null_fert as i32);
        probability *= p1.powi(null_fert as i32) * p0.powi(p0_exp);
        if probability < IBM_MIN_PROB || !probability.is_finite() {
            return IBM_MIN_PROB;
        }

        for i in 1..=null_fert {
            let numer = (m as isize) - (null_fert as isize) - (i as isize) + 1;
            probability *= (numer as f64) / (i as f64);
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return IBM_MIN_PROB;
            }
        }

        for i in 1..=l {
            let fert = info.fertility_of_i(i);
            let s = info.src_sentence[i].as_deref();
            probability *= factorial_f64(fert) * self.model.fertility_prob(fert, s);
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return IBM_MIN_PROB;
            }
        }

        for j in 1..=m {
            let t = &info.trg_sentence[j];
            let i = info.alignment[j];
            let s = info.src_sentence[i].as_deref();
            probability *= self.model.translation_prob(t, s) * self.distortion_prob(j, i, l, m);
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return IBM_MIN_PROB;
            }
        }

        probability
    }

    fn train_step(&mut self, corpus: &mut [AlignedSent]) -> Result<()> {
        let mut counts = Model3Counts::default();

        for sent in corpus.iter_mut() {
            let l = sent.mots().len();
            let m = sent.words().len();
            let (sampled, best) = self
                .model
                .sample_with(sent, |info| Ok(self.prob_t_a_given_s(info)))?;
            sent.set_alignment(best.zero_indexed_alignment())?;

            let mut total_count = 0.0;
            let mut probs = Vec::with_capacity(sampled.len());
            for info in sampled.values() {
                let p = self.prob_t_a_given_s(info);
                total_count += p;
                probs.push((info, p));
            }
            if total_count <= 0.0 {
                continue;
            }

            for (info, p) in probs {
                let normalized = p / total_count;
                for j in 1..=m {
                    counts.base.update_lexical_translation(normalized, info, j);
                    let i = info.alignment[j];
                    *counts.distortion.entry((j, i, l, m)).or_insert(0.0) += normalized;
                    *counts.distortion_for_any_j.entry((i, l, m)).or_insert(0.0) += normalized;
                }
                counts.base.update_null_generation(normalized, info);
                counts.base.update_fertility(normalized, info);
            }
        }

        let existing_alignment = self.model.alignment_table.clone();
        self.model.reset_probabilities();
        self.model.alignment_table = existing_alignment;
        self.distortion_table.clear();

        self.model
            .maximize_lexical_translation_probabilities(&counts.base);
        for (&(j, i, l, m), &num) in &counts.distortion {
            let denom = counts
                .distortion_for_any_j
                .get(&(i, l, m))
                .copied()
                .unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.distortion_table
                .insert((j, i, l, m), estimate.max(IBM_MIN_PROB));
        }
        self.model.maximize_fertility_probabilities(&counts.base);
        self.model
            .maximize_null_generation_probabilities(&counts.base);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translate::api::Alignment;

    #[test]
    fn ibm3_matches_nltk_doctest_golden_values() {
        let mut bitext = vec![
            AlignedSent::from_slices(
                &["klein", "ist", "das", "haus"],
                &["the", "house", "is", "small"],
            ),
            AlignedSent::from_slices(
                &["das", "haus", "war", "ja", "groß"],
                &["the", "house", "was", "big"],
            ),
            AlignedSent::from_slices(
                &["das", "buch", "ist", "ja", "klein"],
                &["the", "book", "is", "small"],
            ),
            AlignedSent::from_slices(
                &["ein", "haus", "ist", "klein"],
                &["a", "house", "is", "small"],
            ),
            AlignedSent::from_slices(&["das", "haus"], &["the", "house"]),
            AlignedSent::from_slices(&["das", "buch"], &["the", "book"]),
            AlignedSent::from_slices(&["ein", "buch"], &["a", "book"]),
            AlignedSent::from_slices(
                &["ich", "fasse", "das", "buch", "zusammen"],
                &["i", "summarize", "the", "book"],
            ),
            AlignedSent::from_slices(&["fasse", "zusammen"], &["summarize"]),
        ];
        let ibm3 = IBMModel3::train(&mut bitext, 5).unwrap();
        assert!((ibm3.prob("buch", Some("book")) - 1.0).abs() < 1e-3);
        assert!(ibm3.prob("das", Some("book")) < 1e-3);
        assert!((ibm3.prob("ja", None) - 1.0).abs() < 1e-3);
        assert!((ibm3.distortion_prob(1, 1, 2, 2) - 1.0).abs() < 1e-3);
        assert!(ibm3.distortion_prob(1, 2, 2, 2) < 1e-3);
        assert!((ibm3.distortion_prob(2, 2, 4, 5) - 0.75).abs() < 1e-3);
        assert!((ibm3.fertility_prob(2, Some("summarize")) - 1.0).abs() < 1e-3);
        assert!((ibm3.fertility_prob(1, Some("book")) - 1.0).abs() < 1e-3);
        assert!((ibm3.p1() - 0.054).abs() < 1e-3);
        assert_eq!(
            bitext[2].alignment(),
            &Alignment::new([
                (0, Some(0)),
                (1, Some(1)),
                (2, Some(2)),
                (3, None),
                (4, Some(3))
            ])
        );
    }
}
