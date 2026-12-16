//! IBM Model 5 vacancy-tracking alignment model (Brown et al., 1993).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::translate::api::AlignedSent;
use crate::translate::ibm_model::{
    AlignmentInfo, Counts, IBM_MIN_PROB, IBMModel, IbmTrainConfig, factorial_f64,
    longest_target_sentence_length,
};
use crate::translate::ibm4::IBMModel4;

/// Pruning factor relative to best Model 4 score used during IBM Model 5 alignment sampling.
pub const IBM5_MIN_SCORE_FACTOR: f64 = 0.2;

#[derive(Debug, Clone)]
struct Slots {
    occupied: Vec<bool>,
}

impl Slots {
    fn new(target_sentence_length: usize) -> Self {
        Self {
            occupied: vec![false; target_sentence_length + 1],
        }
    }

    fn len(&self) -> usize {
        self.occupied.len().saturating_sub(1)
    }

    fn occupy(&mut self, position: usize) {
        if position < self.occupied.len() {
            self.occupied[position] = true;
        }
    }

    fn vacancies_at(&self, position: usize) -> isize {
        let end = position.min(self.len());
        let mut count = 0isize;
        for &occupied in self.occupied.iter().take(end + 1).skip(1) {
            if !occupied {
                count += 1;
            }
        }
        count
    }
}

#[derive(Debug, Default)]
struct Model5Counts {
    base: Counts,
    head_vacancy: BTreeMap<(isize, isize, usize), f64>,
    head_vacancy_for_any_dv: BTreeMap<(isize, usize), f64>,
    non_head_vacancy: BTreeMap<(isize, isize, usize), f64>,
    non_head_vacancy_for_any_dv: BTreeMap<(isize, usize), f64>,
}

// DD:DQ-115 — Implement deterministic pure-Rust IBMModel5 with vacancy tracking and Model 4 pruning.
/// IBM Model 5 translation alignment model tracking vacant target slots to eliminate deficiency.
#[derive(Debug, Clone)]
pub struct IBMModel5 {
    model: IBMModel,
    src_classes: BTreeMap<String, usize>,
    trg_classes: BTreeMap<String, usize>,
    head_distortion_table: BTreeMap<(isize, Option<usize>, usize), f64>,
    non_head_distortion_table: BTreeMap<(isize, usize), f64>,
    head_vacancy_table: BTreeMap<(isize, isize, usize), f64>,
    non_head_vacancy_table: BTreeMap<(isize, isize, usize), f64>,
    uniform_max_m: Option<usize>,
}

impl IBMModel5 {
    /// Pruning factor matching Python `IBMModel5.MIN_SCORE_FACTOR`.
    pub const MIN_SCORE_FACTOR: f64 = IBM5_MIN_SCORE_FACTOR;

    /// Train an [`IBMModel5`] on `corpus` for `iterations` EM steps using explicit word classes.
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

    /// Train an [`IBMModel5`] on `corpus` using an explicit [`IbmTrainConfig`] and word classes.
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
        IBMModel4::validate_word_classes(corpus, &source_word_classes, &target_word_classes)?;

        let ibm4 =
            IBMModel4::train_with_config(corpus, config, source_word_classes, target_word_classes)?;
        let parts = ibm4.into_parts();
        let max_m = longest_target_sentence_length(corpus);
        let mut ibm5 = Self {
            model: parts.model,
            src_classes: parts.src_classes,
            trg_classes: parts.trg_classes,
            head_distortion_table: parts.head_distortion_table,
            non_head_distortion_table: parts.non_head_distortion_table,
            head_vacancy_table: BTreeMap::new(),
            non_head_vacancy_table: BTreeMap::new(),
            uniform_max_m: Some(max_m),
        };

        for _ in 0..config.iterations {
            ibm5.train_step(corpus)?;
        }
        Ok(ibm5)
    }

    /// Borrow the underlying [`IBMModel`] tables.
    #[must_use]
    pub fn model(&self) -> &IBMModel {
        &self.model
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

    /// Return the head vacancy table keyed by `(dv, max_v, trg_class)`.
    #[must_use]
    pub fn head_vacancy_table(&self) -> &BTreeMap<(isize, isize, usize), f64> {
        &self.head_vacancy_table
    }

    /// Return the non-head vacancy table keyed by `(dv, max_v, trg_class)`.
    #[must_use]
    pub fn non_head_vacancy_table(&self) -> &BTreeMap<(isize, isize, usize), f64> {
        &self.non_head_vacancy_table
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

    /// Look up `v_head(dv | max_v, trg_class)`.
    #[must_use]
    pub fn head_vacancy_prob(&self, dv: isize, max_v: isize, trg_class: usize) -> f64 {
        if let Some(&val) = self.head_vacancy_table.get(&(dv, max_v, trg_class)) {
            return val;
        }
        if let Some(max_m) = self.uniform_max_m
            && max_v >= 1
            && (max_v as usize) <= max_m
            && dv >= -((max_m as isize) - 1)
            && dv <= (max_m as isize)
        {
            return 1.0 / (2.0 * (max_v as f64));
        }
        IBM_MIN_PROB
    }

    /// Look up `v_non_head(dv | max_v, trg_class)`.
    #[must_use]
    pub fn non_head_vacancy_prob(&self, dv: isize, max_v: isize, trg_class: usize) -> f64 {
        if let Some(&val) = self.non_head_vacancy_table.get(&(dv, max_v, trg_class)) {
            return val;
        }
        if let Some(max_m) = self.uniform_max_m
            && max_v >= 1
            && (max_v as usize) <= max_m
            && dv >= -((max_m as isize) - 1)
            && dv <= (max_m as isize)
        {
            return 1.0 / (2.0 * (max_v as f64));
        }
        IBM_MIN_PROB
    }

    /// Align `sentence_pair` in place using Model 4 hill-climbing/pegging as in NLTK `IBMModel5`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn align(&self, sentence_pair: &mut AlignedSent) -> Result<()> {
        IBMModel4::validate_word_classes(
            std::slice::from_ref(sentence_pair),
            &self.src_classes,
            &self.trg_classes,
        )?;
        let (_sampled, best) = self.sample_pruned(sentence_pair)?;
        sentence_pair.set_alignment(best.zero_indexed_alignment())
    }

    /// Align all sentences in `corpus` in place.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn align_all(&self, corpus: &mut [AlignedSent]) -> Result<()> {
        for sent in corpus {
            self.align(sent)?;
        }
        Ok(())
    }

    fn model4_score(&self, info: &AlignmentInfo) -> Result<f64> {
        IBMModel4::model4_prob_t_a_given_s(
            info,
            &self.model,
            &self.src_classes,
            &self.trg_classes,
            |dj, sc, tc| {
                self.head_distortion_table
                    .get(&(dj, sc, tc))
                    .copied()
                    .unwrap_or(IBM_MIN_PROB)
            },
            |dj, tc| {
                self.non_head_distortion_table
                    .get(&(dj, tc))
                    .copied()
                    .unwrap_or(IBM_MIN_PROB)
            },
        )
    }

    fn sample_pruned(
        &self,
        sentence_pair: &AlignedSent,
    ) -> Result<(BTreeMap<Vec<usize>, AlignmentInfo>, AlignmentInfo)> {
        let (sampled, best) = self
            .model
            .sample_with(sentence_pair, |info| self.model4_score(info))?;

        let mut scored = Vec::with_capacity(sampled.len());
        let mut best_score = 0.0_f64;
        for (key, info) in sampled {
            let s = self.model4_score(&info)?;
            if s > best_score {
                best_score = s;
            }
            scored.push((key, info, s));
        }
        let threshold = IBM5_MIN_SCORE_FACTOR * best_score;
        let mut pruned = BTreeMap::new();
        for (key, info, s) in scored {
            if s > threshold {
                pruned.insert(key, info);
            }
        }
        Ok((pruned, best))
    }

    fn prob_t_a_given_s(&self, info: &AlignmentInfo) -> Result<f64> {
        let l = info.src_sentence.len().saturating_sub(1);
        let m = info.trg_sentence.len().saturating_sub(1);
        let p1 = self.model.p1;
        let p0 = 1.0 - p1;
        let mut slots = Slots::new(m);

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
            fert_term *= factorial_f64(fert) * self.model.fertility_prob(fert, s);
            if fert_term < IBM_MIN_PROB || !fert_term.is_finite() {
                fert_term = IBM_MIN_PROB;
                break;
            }
        }
        probability *= fert_term;
        if probability < IBM_MIN_PROB || !probability.is_finite() {
            return Ok(IBM_MIN_PROB);
        }

        // Lexical translation term.
        for j in 1..=m {
            let t = &info.trg_sentence[j];
            let i = info.alignment[j];
            let s = info.src_sentence[i].as_deref();
            probability *= self.model.translation_prob(t, s);
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return Ok(IBM_MIN_PROB);
            }
        }

        // Vacancy term.
        for i in 1..=l {
            let tablet = &info.cepts[i];
            let tablet_len = tablet.len();
            if tablet_len == 0 {
                continue;
            }
            let mut total_vacancies = slots.vacancies_at(slots.len());
            let mut value = 1.0;

            let j_head = tablet[0];
            let prev_cept = info.previous_cept(j_head);
            let prev_center = info.center_of_cept(prev_cept);
            let dv = slots.vacancies_at(j_head) - slots.vacancies_at(prev_center);
            let max_v = total_vacancies - (tablet_len as isize) + 1;
            let trg_word = &info.trg_sentence[j_head];
            let &trg_cls = self.trg_classes.get(trg_word).ok_or_else(|| {
                NltkError::domain(
                    "translate",
                    format!("missing target word class for `{trg_word}`"),
                )
            })?;
            value *= self.head_vacancy_prob(dv, max_v, trg_cls);
            slots.occupy(j_head);
            total_vacancies -= 1;
            if value < IBM_MIN_PROB || !value.is_finite() {
                return Ok(IBM_MIN_PROB);
            }

            for k in 1..tablet_len {
                let prev_pos = tablet[k - 1];
                let prev_vac = slots.vacancies_at(prev_pos);
                let j = tablet[k];
                let dv_k = slots.vacancies_at(j) - prev_vac;
                let max_v_k = total_vacancies - (tablet_len as isize) + (k as isize) + 1 - prev_vac;
                let tw = &info.trg_sentence[j];
                let &tc = self.trg_classes.get(tw).ok_or_else(|| {
                    NltkError::domain("translate", format!("missing target word class for `{tw}`"))
                })?;
                value *= self.non_head_vacancy_prob(dv_k, max_v_k, tc);
                slots.occupy(j);
                total_vacancies -= 1;
                if value < IBM_MIN_PROB || !value.is_finite() {
                    return Ok(IBM_MIN_PROB);
                }
            }

            probability *= value;
            if probability < IBM_MIN_PROB || !probability.is_finite() {
                return Ok(IBM_MIN_PROB);
            }
        }

        Ok(probability)
    }

    fn train_step(&mut self, corpus: &mut [AlignedSent]) -> Result<()> {
        let mut counts = Model5Counts::default();

        for sent in corpus.iter_mut() {
            let l = sent.mots().len();
            let m = sent.words().len();
            let (sampled, best) = self.sample_pruned(sent)?;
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
                }

                let mut slots = Slots::new(m);
                for i in 1..=l {
                    let tablet = &info.cepts[i];
                    let tablet_len = tablet.len();
                    if tablet_len == 0 {
                        continue;
                    }
                    let mut total_vacancies = slots.vacancies_at(slots.len());
                    let j_head = tablet[0];
                    let prev_cept = info.previous_cept(j_head);
                    let prev_center = info.center_of_cept(prev_cept);
                    let dv = slots.vacancies_at(j_head) - slots.vacancies_at(prev_center);
                    let max_v = total_vacancies - (tablet_len as isize) + 1;
                    let tw = &info.trg_sentence[j_head];
                    let &tc = self.trg_classes.get(tw).ok_or_else(|| {
                        NltkError::domain(
                            "translate",
                            format!("missing target word class for `{tw}`"),
                        )
                    })?;
                    *counts.head_vacancy.entry((dv, max_v, tc)).or_insert(0.0) += normalized;
                    *counts
                        .head_vacancy_for_any_dv
                        .entry((max_v, tc))
                        .or_insert(0.0) += normalized;
                    slots.occupy(j_head);
                    total_vacancies -= 1;

                    for k in 1..tablet_len {
                        let prev_pos = tablet[k - 1];
                        let prev_vac = slots.vacancies_at(prev_pos);
                        let j = tablet[k];
                        let dv_k = slots.vacancies_at(j) - prev_vac;
                        let max_v_k =
                            total_vacancies - (tablet_len as isize) + (k as isize) + 1 - prev_vac;
                        let tw_k = &info.trg_sentence[j];
                        let &tc_k = self.trg_classes.get(tw_k).ok_or_else(|| {
                            NltkError::domain(
                                "translate",
                                format!("missing target word class for `{tw_k}`"),
                            )
                        })?;
                        *counts
                            .non_head_vacancy
                            .entry((dv_k, max_v_k, tc_k))
                            .or_insert(0.0) += normalized;
                        *counts
                            .non_head_vacancy_for_any_dv
                            .entry((max_v_k, tc_k))
                            .or_insert(0.0) += normalized;
                        slots.occupy(j);
                        total_vacancies -= 1;
                    }
                }

                counts.base.update_null_generation(normalized, info);
                counts.base.update_fertility(normalized, info);
            }
        }

        let existing_alignment = self.model.alignment_table.clone();
        self.model.reset_probabilities();
        self.model.alignment_table = existing_alignment;
        self.head_vacancy_table.clear();
        self.non_head_vacancy_table.clear();
        self.uniform_max_m = None;

        self.model
            .maximize_lexical_translation_probabilities(&counts.base);
        for (&(dv, max_v, tc), &num) in &counts.head_vacancy {
            let denom = counts
                .head_vacancy_for_any_dv
                .get(&(max_v, tc))
                .copied()
                .unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.head_vacancy_table
                .insert((dv, max_v, tc), estimate.max(IBM_MIN_PROB));
        }
        for (&(dv, max_v, tc), &num) in &counts.non_head_vacancy {
            let denom = counts
                .non_head_vacancy_for_any_dv
                .get(&(max_v, tc))
                .copied()
                .unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.non_head_vacancy_table
                .insert((dv, max_v, tc), estimate.max(IBM_MIN_PROB));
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
    fn ibm5_matches_nltk_doctest_golden_values() {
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

        let ibm5 = IBMModel5::train(&mut bitext, 5, src_classes, trg_classes).unwrap();
        assert!((ibm5.head_vacancy_prob(1, 1, 1) - 1.0).abs() < 1e-3);
        assert!(ibm5.head_vacancy_prob(2, 1, 1) < 1e-3);
        assert!((ibm5.non_head_vacancy_prob(3, 3, 6) - 1.0).abs() < 1e-3);
        assert!((ibm5.fertility_prob(2, Some("summarize")) - 1.0).abs() < 1e-3);
        assert!((ibm5.fertility_prob(1, Some("book")) - 1.0).abs() < 1e-3);
        assert!((ibm5.p1() - 0.033).abs() < 1e-3);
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
