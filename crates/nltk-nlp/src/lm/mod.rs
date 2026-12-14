//! Pure-Rust deterministic n-gram language models ([`MLE`], [`Lidstone`], [`Laplace`],
//! [`StupidBackoff`], [`AbsoluteDiscountingInterpolated`], [`WittenBellInterpolated`],
//! [`KneserNeyInterpolated`]), [`Vocabulary`], [`NgramCounter`], preprocessing utilities,
//! and [`smoothing`] estimators.
//!
//! Mirrors Python `nltk.lm` with bounded distinct n-gram counts, explicit PRNG seeds for text
//! generation, and deterministic `BTreeMap` backing tables.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::lm::{LanguageModel, MLE, padded_everygram_pipeline};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let corpus = vec![vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]];
//! let (train, vocab) = padded_everygram_pipeline(2, &corpus)?;
//! let mut lm = MLE::new(2)?;
//! lm.fit(&train, Some(&vocab))?;
//! assert!((lm.score("b", Some(&["a"]))? - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod counter;
pub mod models;
pub mod preprocessing;
pub mod smoothing;
pub mod vocabulary;

pub use api::{LanguageModel, NEG_INF, POS_INF, log_base2};
pub use counter::NgramCounter;
pub use models::{
    AbsoluteDiscountingInterpolated, DEFAULT_STUPID_BACKOFF_ALPHA, InterpolatedLanguageModel,
    KneserNeyInterpolated, Laplace, Lidstone, MLE, StupidBackoff, WittenBellInterpolated,
};
pub use preprocessing::{
    DEFAULT_LEFT_PAD_SYMBOL, DEFAULT_RIGHT_PAD_SYMBOL, NgramSentences, pad_both_ends,
    padded_everygram_pipeline, padded_everygrams,
};
pub use smoothing::{
    AbsoluteDiscounting, DEFAULT_ABSOLUTE_DISCOUNT, DEFAULT_KNESER_NEY_DISCOUNT, KneserNey,
    Smoothing, WittenBell,
};
pub use vocabulary::{DEFAULT_UNK_CUTOFF, DEFAULT_UNK_LABEL, Vocabulary, VocabularyConfig};

#[cfg(test)]
mod tests {
    use nltk_resf_infra::NltkError;

    use super::*;
    use crate::limits::NlpLimits;

    fn upstream_vocab() -> Vocabulary {
        Vocabulary::from_tokens(
            ["a", "b", "c", "d", "z", "<s>", "</s>"],
            VocabularyConfig::new().with_unk_cutoff(1),
        )
        .unwrap()
    }

    fn upstream_training_sentences() -> Vec<Vec<&'static str>> {
        vec![vec!["a", "b", "c", "d"], vec!["e", "g", "a", "d", "b", "e"]]
    }

    fn build_ngrams(order: usize) -> Vec<Vec<Vec<String>>> {
        upstream_training_sentences()
            .iter()
            .map(|sent| padded_everygrams(order, sent).unwrap())
            .collect()
    }

    #[test]
    fn vocabulary_cutoff_membership_and_lookup() {
        let vocab = Vocabulary::from_tokens(
            [
                "z", "a", "b", "c", "f", "d", "e", "g", "a", "d", "b", "e", "w",
            ],
            VocabularyConfig::new().with_unk_cutoff(2),
        )
        .unwrap();
        assert_eq!(vocab.cutoff(), 2);
        assert_eq!(vocab.len(), 5);
        assert!(vocab.contains("a"));
        assert!(!vocab.contains("c"));
        assert!(vocab.contains("<UNK>"));
        assert_eq!(vocab.lookup("a"), "a");
        assert_eq!(vocab.lookup("c"), "<UNK>");
        assert_eq!(
            vocab.to_string(),
            "<Vocabulary with cutoff=2 unk_label='<UNK>' and 5 items>"
        );
        assert!(Vocabulary::new(VocabularyConfig::new().with_unk_cutoff(0)).is_err());
    }

    #[test]
    fn ngram_counter_cwe770_bound_and_counts() {
        let (train, _) = padded_everygram_pipeline(2, &[vec!["a", "b", "c"]]).unwrap();
        let counter = NgramCounter::from_sentences(&train).unwrap();
        assert_eq!(counter.unigram_count("a"), 1);
        assert_eq!(counter.N(), 9);

        // Enforce max_distinct_ngrams strictly before insertion.
        let mut bounded = NgramCounter::with_max_distinct_ngrams(5).unwrap();
        let oversized: Vec<Vec<String>> = (0..10).map(|i| vec![format!("w{i}")]).collect();
        assert!(matches!(
            bounded.update(&[oversized]),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert_eq!(bounded.distinct_count(), 5);

        // Repetitive corpus with few distinct n-grams must not trip the bound.
        let mut rep = NgramCounter::with_max_distinct_ngrams(10).unwrap();
        let repeated: Vec<Vec<String>> = (0..1000).map(|_| vec!["the".to_string()]).collect();
        rep.update(&[repeated]).unwrap();
        assert_eq!(rep.distinct_count(), 1);
        assert_eq!(rep.N(), 1000);
    }

    #[test]
    fn mle_lidstone_laplace_match_upstream_unit_tests() {
        let bigram_data = build_ngrams(2);
        let mut mle =
            MLE::with_options(2, Some(upstream_vocab()), None, NlpLimits::default()).unwrap();
        mle.fit(&bigram_data, None).unwrap();
        assert!((mle.score("d", Some(&["c"])).unwrap() - 1.0).abs() < 1e-12);
        assert!((mle.score("d", Some(&["e"])).unwrap() - 0.0).abs() < 1e-12);
        assert_eq!(mle.logscore("d", Some(&["e"])).unwrap(), NEG_INF);
        assert!((mle.score("a", None).unwrap() - 2.0 / 14.0).abs() < 1e-12);
        assert!((mle.score("y", None).unwrap() - 3.0 / 14.0).abs() < 1e-12);

        let trained: Vec<Vec<String>> = vec![
            vec!["<s>".into(), "a".into()],
            vec!["a".into(), "b".into()],
            vec!["b".into(), "<UNK>".into()],
            vec!["<UNK>".into(), "a".into()],
            vec!["a".into(), "d".into()],
            vec!["d".into(), "</s>".into()],
        ];
        assert!((mle.entropy(&trained).unwrap() - 1.0975).abs() < 1e-3);
        assert!((mle.perplexity(&trained).unwrap() - 2.1398).abs() < 1e-3);

        let untrained = vec![vec!["a".to_string(), "c".to_string()]];
        assert_eq!(mle.entropy(&untrained).unwrap(), POS_INF);
        assert_eq!(mle.perplexity(&untrained).unwrap(), POS_INF);

        let mut lid =
            Lidstone::with_options(0.1, 2, Some(upstream_vocab()), None, NlpLimits::default())
                .unwrap();
        lid.fit(&bigram_data, None).unwrap();
        assert!((lid.score("d", Some(&["c"])).unwrap() - 1.1 / 1.8).abs() < 1e-12);
        assert!((lid.score("a", None).unwrap() - 2.1 / 14.8).abs() < 1e-12);
        assert!((lid.score("y", None).unwrap() - 3.1 / 14.8).abs() < 1e-12);

        let mut lap =
            Laplace::with_options(2, Some(upstream_vocab()), None, NlpLimits::default()).unwrap();
        lap.fit(&bigram_data, None).unwrap();
        assert_eq!(lap.gamma(), 1.0);
        assert!((lap.score("d", Some(&["c"])).unwrap() - 2.0 / 9.0).abs() < 1e-12);
        assert!((lap.score("a", None).unwrap() - 3.0 / 22.0).abs() < 1e-12);
    }

    #[test]
    fn interpolated_and_stupid_backoff_match_upstream_unit_tests() {
        let trigram_data = build_ngrams(3);

        // WittenBellInterpolated(3)
        let mut wb = WittenBellInterpolated::with_options(
            3,
            Some(upstream_vocab()),
            None,
            NlpLimits::default(),
        )
        .unwrap();
        wb.fit(&trigram_data, None).unwrap();
        let expected_wb_b = 0.5 * 0.5 + 0.5 * (1.0 / 18.0);
        let expected_wb_ab = 0.5 + 0.5 * expected_wb_b;
        assert!((wb.score("c", Some(&["b"])).unwrap() - expected_wb_b).abs() < 1e-12);
        assert!((wb.score("c", Some(&["a", "b"])).unwrap() - expected_wb_ab).abs() < 1e-12);
        assert!((wb.score("c", Some(&["z", "b"])).unwrap() - expected_wb_b).abs() < 1e-12);

        // AbsoluteDiscountingInterpolated(3, discount=0.75)
        let mut ad = AbsoluteDiscountingInterpolated::with_options(
            3,
            0.75,
            Some(upstream_vocab()),
            None,
            NlpLimits::default(),
        )
        .unwrap();
        ad.fit(&trigram_data, None).unwrap();
        let expected_ad_b = 0.125 + 0.75 * (1.0 / 18.0);
        let expected_ad_ab = 0.25 + 0.75 * expected_ad_b;
        assert!((ad.score("c", Some(&["b"])).unwrap() - expected_ad_b).abs() < 1e-12);
        assert!((ad.score("c", Some(&["a", "b"])).unwrap() - expected_ad_ab).abs() < 1e-12);

        // KneserNeyInterpolated(3, discount=0.75) + cache refresh across multiple fit() calls
        let mut kn = KneserNeyInterpolated::with_options(
            3,
            0.75,
            Some(upstream_vocab()),
            None,
            NlpLimits::default(),
        )
        .unwrap();
        kn.fit(&trigram_data[..1], None).unwrap();
        let _ = kn.score("c", Some(&["a", "b"])).unwrap();
        kn.fit(&trigram_data[1..], None).unwrap();
        let expected_kn_b = 0.125 + 0.75 * (1.0 / 14.0);
        let expected_kn_ab = 0.25 + 0.75 * expected_kn_b;
        assert!((kn.score("c", None).unwrap() - 1.0 / 14.0).abs() < 1e-12);
        assert!((kn.score("y", None).unwrap() - 3.0 / 14.0).abs() < 1e-12);
        assert!((kn.score("c", Some(&["b"])).unwrap() - expected_kn_b).abs() < 1e-12);
        assert!((kn.score("c", Some(&["a", "b"])).unwrap() - expected_kn_ab).abs() < 1e-12);

        // StupidBackoff(3, alpha=0.4)
        let mut sb =
            StupidBackoff::with_options(0.4, 3, Some(upstream_vocab()), None, NlpLimits::default())
                .unwrap();
        sb.fit(&trigram_data, None).unwrap();
        assert!((sb.score("c", Some(&["z", "b"])).unwrap() - 0.2).abs() < 1e-12);

        // Valid distributions sum to 1.0 over vocabulary.
        let vocab_items = wb.vocab().items();
        let wb_sum: f64 = vocab_items
            .iter()
            .map(|w| wb.score(w, Some(&["a"])).unwrap())
            .sum();
        assert!((wb_sum - 1.0).abs() < 1e-9);
        let ad_sum: f64 = vocab_items
            .iter()
            .map(|w| ad.score(w, Some(&["a"])).unwrap())
            .sum();
        assert!((ad_sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn generate_is_deterministic_by_seed_and_respects_long_unigram_context() {
        let (train, vocab) = padded_everygram_pipeline(
            2,
            &[vec!["a", "b", "c"], vec!["a", "c", "d", "c", "e", "f"]],
        )
        .unwrap();
        let mut mle = MLE::new(2).unwrap();
        mle.fit(&train, Some(&vocab)).unwrap();

        let g1 = mle.generate(5, Some(&["c"]), 42).unwrap();
        let g2 = mle.generate(5, Some(&["c"]), 42).unwrap();
        assert_eq!(g1.len(), 5);
        assert_eq!(g1, g2);
        assert_eq!(mle.generate_one(Some(&["a", "b"]), 7).unwrap(), "c");

        // Long context on order-1 model matches empty context.
        let mut sb1 =
            StupidBackoff::with_options(0.4, 1, Some(upstream_vocab()), None, NlpLimits::default())
                .unwrap();
        sb1.fit(
            &[
                vec![vec!["a".into()]],
                vec![vec!["b".into()]],
                vec![vec!["a".into()]],
            ],
            None,
        )
        .unwrap();
        let long_ctx: Vec<&str> = vec!["x"; 200];
        assert_eq!(
            sb1.score("a", Some(&long_ctx)).unwrap(),
            sb1.score("a", None).unwrap()
        );
    }
}
