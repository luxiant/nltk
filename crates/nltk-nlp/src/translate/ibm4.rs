//! IBM Model 4 relative-distortion alignment model over word classes (Brown et al., 1993).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::translate::api::AlignedSent;
use crate::translate::ibm_model::{
    AlignmentInfo, Counts, IBM_MIN_PROB, IBMModel, IbmTrainConfig, factorial_f64,
    longest_target_sentence_length,
};
use crate::translate::ibm3::IBMModel3;

#[derive(Debug, Default)]
struct Model4Counts {
    base: Counts,
    head_distortion: BTreeMap<(isize, Option<usize>, usize), f64>,
    head_distortion_for_any_dj: BTreeMap<(Option<usize>, usize), f64>,
    non_head_distortion: BTreeMap<(isize, usize), f64>,
    non_head_distortion_for_any_dj: BTreeMap<usize, f64>,
}

pub(crate) struct Model4Parts {
    pub(crate) model: IBMModel,
    pub(crate) src_classes: BTreeMap<String, usize>,
    pub(crate) trg_classes: BTreeMap<String, usize>,
    pub(crate) head_distortion_table: BTreeMap<(isize, Option<usize>, usize), f64>,
    pub(crate) non_head_distortion_table: BTreeMap<(isize, usize), f64>,
}

// DD:DQ-115 — Implement deterministic pure-Rust IBMModel4 with word classes and head/non-head distortion.
/// IBM Model 4 translation alignment model conditioning relative distortion on source and target word classes.
#[derive(Debug, Clone)]
pub struct IBMModel4 {
    model: IBMModel,
    src_classes: BTreeMap<String, usize>,
    trg_classes: BTreeMap<String, usize>,
    head_distortion_table: BTreeMap<(isize, Option<usize>, usize), f64>,
    non_head_distortion_table: BTreeMap<(isize, usize), f64>,
    uniform_init: Option<(usize, f64)>,
}

impl IBMModel4 {
    /// Train an [`IBMModel4`] on `corpus` for `iterations` EM steps using explicit word classes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn train(
        corpus: &mut [AlignedSent],
        iterations: usize,
        source_word_classes: BTreeMap<String, usize>,
        target_word_classes: BTreeMap<String, usize>,
    ) -> Result<Self> {
        Self::train_with_config(
            corpus,
            &IbmTrainConfig::new(iterations),
            source_word_classes,
            target_word_classes,
        )
    }

    /// Train an [`IBMModel4`] on `corpus` using an explicit [`IbmTrainConfig`] and word classes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_config(
        corpus: &mut [AlignedSent],
        config: &IbmTrainConfig,
        source_word_classes: BTreeMap<String, usize>,
        target_word_classes: BTreeMap<String, usize>,
    ) -> Result<Self> {
        config.validate_corpus(corpus)?;
        Self::validate_word_classes(corpus, &source_word_classes, &target_word_classes)?;

        let ibm3 = IBMModel3::train_with_config(corpus, config)?;
        let mut ibm4 = Self {
            model: ibm3.into_model(),
            src_classes: source_word_classes,
            trg_classes: target_word_classes,
            head_distortion_table: BTreeMap::new(),
            non_head_distortion_table: BTreeMap::new(),
            uniform_init: None,
        };
        ibm4.set_uniform_probabilities(corpus);

        for _ in 0..config.iterations {
            ibm4.train_step(corpus)?;
        }
        Ok(ibm4)
    }

    pub(crate) fn validate_word_classes(
        corpus: &[AlignedSent],
        src_classes: &BTreeMap<String, usize>,
        trg_classes: &BTreeMap<String, usize>,
    ) -> Result<()> {
        for sent in corpus {
            for s in sent.mots() {
                if !src_classes.contains_key(s) {
                    return Err(NltkError::domain(
                        "translate",
                        format!("missing source word class for `{s}`"),
                    ));
                }
            }
            for t in sent.words() {
                if !trg_classes.contains_key(t) {
                    return Err(NltkError::domain(
                        "translate",
                        format!("missing target word class for `{t}`"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Borrow the underlying [`IBMModel`] tables.
    #[must_use]
    pub fn model(&self) -> &IBMModel {
        &self.model
    }

    /// Return source word class assignments.
    #[must_use]
    pub fn src_classes(&self) -> &BTreeMap<String, usize> {
        &self.src_classes
    }

    /// Return target word class assignments.
    #[must_use]
    pub fn trg_classes(&self) -> &BTreeMap<String, usize> {
        &self.trg_classes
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

    /// Return the head-word distortion table keyed by `(dj, Option<src_class>, trg_class)`.
    #[must_use]
    pub fn head_distortion_table(&self) -> &BTreeMap<(isize, Option<usize>, usize), f64> {
        &self.head_distortion_table
    }

    /// Return the non-head-word distortion table keyed by `(dj, trg_class)`.
    #[must_use]
    pub fn non_head_distortion_table(&self) -> &BTreeMap<(isize, usize), f64> {
        &self.non_head_distortion_table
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

    /// Look up `d_head(dj | src_class, trg_class)`.
    #[must_use]
    pub fn head_distortion_prob(
        &self,
        dj: isize,
        src_class: Option<usize>,
        trg_class: usize,
    ) -> f64 {
        if let Some(&val) = self.head_distortion_table.get(&(dj, src_class, trg_class)) {
            return val;
        }
        if let Some((max_m, init_p)) = self.uniform_init
            && dj != 0
            && dj.unsigned_abs() < max_m
        {
            return init_p;
        }
        IBM_MIN_PROB
    }

    /// Look up `d_non_head(dj | trg_class)`.
    #[must_use]
    pub fn non_head_distortion_prob(&self, dj: isize, trg_class: usize) -> f64 {
        if let Some(&val) = self.non_head_distortion_table.get(&(dj, trg_class)) {
            return val;
        }
        if let Some((max_m, init_p)) = self.uniform_init
            && dj != 0
            && dj.unsigned_abs() < max_m
        {
            return init_p;
        }
        IBM_MIN_PROB
    }

    /// Align `sentence_pair` in place using Model 4 hill-climbing and pegging.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn align(&self, sentence_pair: &mut AlignedSent) -> Result<()> {
        Self::validate_word_classes(
            std::slice::from_ref(sentence_pair),
            &self.src_classes,
            &self.trg_classes,
        )?;
        let (_sampled, best) = self
            .model
            .sample_with(sentence_pair, |info| self.prob_t_a_given_s(info))?;
        sentence_pair.set_alignment(best.zero_indexed_alignment())
    }

    /// Align all sentences in `corpus` in place.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn align_all(&self, corpus: &mut [AlignedSent]) -> Result<()> {
        for sent in corpus {
            self.align(sent)?;
        }
        Ok(())
    }

    pub(crate) fn into_parts(self) -> Model4Parts {
        Model4Parts {
            model: self.model,
            src_classes: self.src_classes,
            trg_classes: self.trg_classes,
            head_distortion_table: self.head_distortion_table,
            non_head_distortion_table: self.non_head_distortion_table,
        }
    }

    fn set_uniform_probabilities(&mut self, corpus: &[AlignedSent]) {
        let max_m = longest_target_sentence_length(corpus);
        let initial_prob = if max_m <= 1 {
            IBM_MIN_PROB
        } else {
            1.0 / (2.0 * ((max_m - 1) as f64))
        };
        self.uniform_init = Some((max_m, initial_prob));
    }

    pub(crate) fn model4_prob_t_a_given_s(
        info: &AlignmentInfo,
        model: &IBMModel,
        src_classes: &BTreeMap<String, usize>,
        trg_classes: &BTreeMap<String, usize>,
        head_lookup: impl Fn(isize, Option<usize>, usize) -> f64,
        non_head_lookup: impl Fn(isize, usize) -> f64,
    ) -> Result<f64> {
        let l = info.src_sentence.len().saturating_sub(1);
        let m = info.trg_sentence.len().saturating_sub(1);
        let p1 = model.p1;
        let p0 = 1.0 - p1;

        let mut probability = 1.0;

        // NULL generation term.
        let null_fert = info.fertility_of_i(0);
        let p0_exp = (m as i32) - 2 * (null_fert as i32);
        let mut null_term = p1.powi(null_fert as i32) * p0.powi(p0_exp);
        if null_term < IBM_MIN_PROB || !null_term.is_finite() {
            null_term = IBM_MIN_PROB;
        } else {
            for i in 1..=null_fert {
                let numer = (m as isize) - (null_fert as isize) - (i as isize) + 1;
                null_term *= (numer as f64) / (i as f64);
            }
        }
        probability *= null_term;
        if probability < IBM_MIN_PROB || !probability.is_finite() {
            return Ok(IBM_MIN_PROB);
        }

        // Fertility term.
        let mut fert_term = 1.0;
        for i in 1..=l {
            let fert = info.fertility_of_i(i);
            let s = info.src_sentence[i].as_deref();
            fert_term *= factorial_f64(fert) * model.fertility_prob(fert, s);
            if fert_term < IBM_MIN_PROB || !fert_term.is_finite() {
                fert_term = IBM_MIN_PROB;
                break;
            }
        }
        probability *= fert_term;
        if probability < IBM_MIN_PROB || !probability.is_finite() {
            return Ok(IBM_MIN_PROB);
        }

        // Lexical and distortion terms.
        for j in 1..=m {
            let t = &info.trg_sentence[j];
            let i = info.alignment[j];
            let s = info.src_sentence[i].as_deref();
            probability *= model.translation_prob(t, s);
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return Ok(IBM_MIN_PROB);
            }

            let dist = if i == 0 {
                1.0
            } else if info.is_head_word(j) {
                let prev_cept = info.previous_cept(j);
                let src_cls = match prev_cept {
                    Some(pc) => {
                        let prev_s = info.src_sentence[pc].as_deref().ok_or_else(|| {
                            NltkError::domain("translate", "unexpected NULL previous cept")
                        })?;
                        let &c = src_classes.get(prev_s).ok_or_else(|| {
                            NltkError::domain(
                                "translate",
                                format!("missing source word class for `{prev_s}`"),
                            )
                        })?;
                        Some(c)
                    }
                    None => None,
                };
                let &trg_cls = trg_classes.get(t).ok_or_else(|| {
                    NltkError::domain("translate", format!("missing target word class for `{t}`"))
                })?;
                let dj = (j as isize) - (info.center_of_cept(prev_cept) as isize);
                head_lookup(dj, src_cls, trg_cls)
            } else {
                let prev_pos = info.previous_in_tablet(j).ok_or_else(|| {
                    NltkError::domain(
                        "translate",
                        "non-head word missing previous tablet position",
                    )
                })?;
                let &trg_cls = trg_classes.get(t).ok_or_else(|| {
                    NltkError::domain("translate", format!("missing target word class for `{t}`"))
                })?;
                let dj = (j as isize) - (prev_pos as isize);
                non_head_lookup(dj, trg_cls)
            };

            probability *= dist;
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return Ok(IBM_MIN_PROB);
            }
        }

        Ok(probability)
    }

    fn prob_t_a_given_s(&self, info: &AlignmentInfo) -> Result<f64> {
        Self::model4_prob_t_a_given_s(
            info,
            &self.model,
            &self.src_classes,
            &self.trg_classes,
            |dj, sc, tc| self.head_distortion_prob(dj, sc, tc),
            |dj, tc| self.non_head_distortion_prob(dj, tc),
        )
    }

    fn train_step(&mut self, corpus: &mut [AlignedSent]) -> Result<()> {
        let mut counts = Model4Counts::default();

        for sent in corpus.iter_mut() {
            let m = sent.words().len();
            let (sampled, best) = self
                .model
                .sample_with(sent, |info| self.prob_t_a_given_s(info))?;
            sent.set_alignment(best.zero_indexed_alignment())?;

            let mut total_count = 0.0;
            let mut probs = Vec::with_capacity(sampled.len());
            for info in sampled.values() {
                let p = self.prob_t_a_given_s(info)?;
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
                    if i == 0 {
                        continue;
                    }
                    let t = &info.trg_sentence[j];
                    let &trg_cls = self.trg_classes.get(t).ok_or_else(|| {
                        NltkError::domain(
                            "translate",
                            format!("missing target word class for `{t}`"),
                        )
                    })?;
                    if info.is_head_word(j) {
                        let prev_cept = info.previous_cept(j);
                        let src_cls = match prev_cept {
                            Some(pc) => {
                                let prev_s = info.src_sentence[pc].as_deref().ok_or_else(|| {
                                    NltkError::domain("translate", "unexpected NULL previous cept")
                                })?;
                                let &c = self.src_classes.get(prev_s).ok_or_else(|| {
                                    NltkError::domain(
                                        "translate",
                                        format!("missing source word class for `{prev_s}`"),
                                    )
                                })?;
                                Some(c)
                            }
                            None => None,
                        };
                        let dj = (j as isize) - (info.center_of_cept(prev_cept) as isize);
                        *counts
                            .head_distortion
                            .entry((dj, src_cls, trg_cls))
                            .or_insert(0.0) += normalized;
                        *counts
                            .head_distortion_for_any_dj
                            .entry((src_cls, trg_cls))
                            .or_insert(0.0) += normalized;
                    } else {
                        let prev_j = info.previous_in_tablet(j).ok_or_else(|| {
                            NltkError::domain(
                                "translate",
                                "non-head word missing previous tablet position",
                            )
                        })?;
                        let dj = (j as isize) - (prev_j as isize);
                        *counts
                            .non_head_distortion
                            .entry((dj, trg_cls))
                            .or_insert(0.0) += normalized;
                        *counts
                            .non_head_distortion_for_any_dj
                            .entry(trg_cls)
                            .or_insert(0.0) += normalized;
                    }
                }
                counts.base.update_null_generation(normalized, info);
                counts.base.update_fertility(normalized, info);
            }
        }

        let existing_alignment = self.model.alignment_table.clone();
        self.model.reset_probabilities();
        self.model.alignment_table = existing_alignment;
        self.head_distortion_table.clear();
        self.non_head_distortion_table.clear();
        self.uniform_init = None;

        self.model
            .maximize_lexical_translation_probabilities(&counts.base);
        for (&(dj, sc, tc), &num) in &counts.head_distortion {
            let denom = counts
                .head_distortion_for_any_dj
                .get(&(sc, tc))
                .copied()
                .unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.head_distortion_table
                .insert((dj, sc, tc), estimate.max(IBM_MIN_PROB));
        }
        for (&(dj, tc), &num) in &counts.non_head_distortion {
            let denom = counts
                .non_head_distortion_for_any_dj
                .get(&tc)
                .copied()
                .unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.non_head_distortion_table
                .insert((dj, tc), estimate.max(IBM_MIN_PROB));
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
    fn ibm4_matches_nltk_doctest_golden_values() {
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
        let src_classes: BTreeMap<String, usize> = [
            ("the", 0),
            ("a", 0),
            ("small", 1),
            ("big", 1),
            ("house", 2),
            ("book", 2),
            ("is", 3),
            ("was", 3),
            ("i", 4),
            ("summarize", 5),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let trg_classes: BTreeMap<String, usize> = [
            ("das", 0),
            ("ein", 0),
            ("haus", 1),
            ("buch", 1),
            ("klein", 2),
            ("groß", 2),
            ("ist", 3),
            ("war", 3),
            ("ja", 4),
            ("ich", 5),
            ("fasse", 6),
            ("zusammen", 6),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();

        let ibm4 = IBMModel4::train(&mut bitext, 5, src_classes, trg_classes).unwrap();
        assert!((ibm4.prob("buch", Some("book")) - 1.0).abs() < 1e-3);
        assert!(ibm4.prob("das", Some("book")) < 1e-3);
        assert!((ibm4.prob("ja", None) - 1.0).abs() < 1e-3);
        assert!((ibm4.head_distortion_prob(1, Some(0), 1) - 1.0).abs() < 1e-3);
        assert!(ibm4.head_distortion_prob(2, Some(0), 1) < 1e-3);
        assert!((ibm4.non_head_distortion_prob(3, 6) - 0.5).abs() < 1e-3);
        assert!((ibm4.fertility_prob(2, Some("summarize")) - 1.0).abs() < 1e-3);
        assert!((ibm4.fertility_prob(1, Some("book")) - 1.0).abs() < 1e-3);
        assert!((ibm4.p1() - 0.033).abs() < 1e-3);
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
