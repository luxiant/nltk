//! Pure-Rust statistical and rule-based classifiers ([`NaiveBayesClassifier`],
//! [`DecisionTreeClassifier`], [`MaxentClassifier`], [`ConditionalExponentialClassifier`],
//! [`PositiveNaiveBayesClassifier`], [`TextCat`]), non-pickle Maxent codecs, and evaluation helpers.
//!
//! Mirrors Python `nltk.classify` with `Send + Sync` [`ClassifierI`] / [`MultiClassifierI`]
//! traits, finite-float validation ([`FiniteF64`]), and deterministic `BTreeMap` feature sets.
//!
//! # Examples
//!
//! ```rust
//! use std::collections::BTreeMap;
//! use nltk_resf_nlp::classify::{ClassifierI, FeatureValue, NaiveBayesClassifier};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let f1 = BTreeMap::from([("ends_with".to_owned(), FeatureValue::String("a".to_owned()))]);
//! let f2 = BTreeMap::from([("ends_with".to_owned(), FeatureValue::String("o".to_owned()))]);
//! let clf = NaiveBayesClassifier::train(&[(f1.clone(), "female".to_owned()), (f2, "male".to_owned())])?;
//! assert_eq!(clf.classify(&f1)?, "female");
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod decisiontree;
pub mod maxent;
pub mod naivebayes;
pub mod positivenaivebayes;
pub mod textcat;
pub mod util;

pub use api::{ClassifierI, FeatureSet, FeatureValue, FiniteF64, MultiClassifierI};
pub use decisiontree::{
    DEFAULT_DECISION_TREE_DEPTH_CUTOFF, DEFAULT_DECISION_TREE_ENTROPY_CUTOFF,
    DEFAULT_DECISION_TREE_SUPPORT_CUTOFF, DecisionTreeClassifier, DecisionTreeConfig,
};
pub use maxent::{
    BinaryMaxentFeatureEncoding, ConditionalExponentialClassifier, DEFAULT_MAXENT_MAX_ITER,
    DEFAULT_MAXENT_MAX_NEWTON_ITER, DEFAULT_MAXENT_NEWTON_CONVERGE, MaxentAlgorithm,
    MaxentClassifier, MaxentDecoder, MaxentEncoder, MaxentFeatureEncoding, MaxentTabFiles,
    MaxentTrainConfig, TypedMaxentFeatureEncoding, load_maxent_params,
    load_maxent_params_with_limits, save_maxent_params,
};
pub use naivebayes::NaiveBayesClassifier;
pub use positivenaivebayes::{DEFAULT_POSITIVE_PROB_PRIOR, PositiveNaiveBayesClassifier};
pub use textcat::{DEFAULT_TEXTCAT_OUT_OF_PLACE_PENALTY, TextCat};
pub use util::{
    accuracy, apply_features, apply_features_labeled, apply_features_lazy, attested_labels,
    log_likelihood,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Arc;

    use nltk_resf_core::probability::{FreqDist, ProbDistI};
    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::pathsec::SafeRoot;
    use nltk_resf_infra::{NltkError, SecurityErrorKind};

    use super::*;
    use crate::limits::NlpLimits;

    fn fs_abc(a: Option<i64>, b: i64, c: i64) -> FeatureSet {
        let mut fs = FeatureSet::new();
        match a {
            Some(v) => fs.insert("a".to_string(), FeatureValue::Int(v)),
            None => fs.insert("a".to_string(), FeatureValue::None),
        };
        fs.insert("b".to_string(), FeatureValue::Int(b));
        fs.insert("c".to_string(), FeatureValue::Int(c));
        fs
    }

    fn doctest_train_data() -> Vec<(FeatureSet, String)> {
        vec![
            (fs_abc(Some(1), 1, 1), "y".to_string()),
            (fs_abc(Some(1), 1, 1), "x".to_string()),
            (fs_abc(Some(1), 1, 0), "y".to_string()),
            (fs_abc(Some(0), 1, 1), "x".to_string()),
            (fs_abc(Some(0), 1, 1), "y".to_string()),
            (fs_abc(Some(0), 0, 1), "y".to_string()),
            (fs_abc(Some(0), 1, 0), "x".to_string()),
            (fs_abc(Some(0), 0, 0), "x".to_string()),
            (fs_abc(Some(0), 1, 1), "y".to_string()),
            (fs_abc(None, 1, 0), "x".to_string()),
        ]
    }

    fn doctest_test_data() -> Vec<FeatureSet> {
        vec![
            fs_abc(Some(1), 0, 1),
            fs_abc(Some(1), 0, 0),
            fs_abc(Some(0), 1, 1),
            fs_abc(Some(0), 1, 0),
        ]
    }

    #[test]
    fn finite_f64_rejects_non_finite_and_normalizes_negative_zero() {
        assert!(FiniteF64::new(f64::NAN).is_err());
        assert!(FiniteF64::new(f64::INFINITY).is_err());
        assert!(FiniteF64::new(f64::NEG_INFINITY).is_err());
        let neg_zero = FiniteF64::new(-0.0).unwrap();
        let pos_zero = FiniteF64::new(0.0).unwrap();
        assert_eq!(neg_zero, pos_zero);
        assert_eq!(neg_zero.get().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn naive_bayes_matches_upstream_doctest_golden_parity() {
        let train = doctest_train_data();
        let test = doctest_test_data();
        let clf = NaiveBayesClassifier::train(&train).unwrap();
        assert_eq!(clf.labels(), vec!["x".to_string(), "y".to_string()]);
        assert_eq!(clf.classify_many(&test).unwrap(), vec!["y", "x", "y", "x"]);

        let expected = [
            (0.2500, 0.7500),
            (0.5833, 0.4167),
            (0.3571, 0.6429),
            (0.7000, 0.3000),
        ];
        for (pdist, (ex, ey)) in clf.prob_classify_many(&test).unwrap().iter().zip(expected) {
            assert!((pdist.prob(&"x".to_string()) - ex).abs() < 1e-3);
            assert!((pdist.prob(&"y".to_string()) - ey).abs() < 1e-3);
        }

        let top = clf.most_informative_features(1);
        assert_eq!(top[0], ("c".to_string(), FeatureValue::Int(0)));
        let formatted = clf.format_most_informative_features(5);
        assert!(formatted.contains("Most Informative Features"));
        assert!(formatted.contains("2.3 : 1.0"));
    }

    #[test]
    fn decision_tree_matches_upstream_doctest_and_rejects_prob_classify() {
        let train = doctest_train_data();
        let test = doctest_test_data();
        let config = DecisionTreeConfig::new()
            .with_entropy_cutoff(0.0)
            .with_support_cutoff(0);
        let clf = DecisionTreeClassifier::train_with_config(&train[..9], &config).unwrap();
        assert_eq!(clf.labels(), vec!["x".to_string(), "y".to_string()]);
        assert_eq!(clf.classify_many(&test).unwrap(), vec!["y", "y", "y", "x"]);
        assert!(matches!(
            clf.prob_classify(&test[0]),
            Err(NltkError::Domain { module, .. }) if module == "classify"
        ));
        let pretty = clf.pretty_format(70, "", 4);
        assert!(pretty.contains("c=0?"));
        assert!(pretty.contains("a=0?"));
        let pseudo = clf.pseudocode("", 4);
        assert!(pseudo.contains("if c == 0:"));
    }

    #[test]
    fn maxent_gis_and_iis_match_upstream_doctest_golden_parity() {
        let train = doctest_train_data();
        let test = doctest_test_data();
        let expected = [(0.16, 0.84), (0.46, 0.54), (0.41, 0.59), (0.76, 0.24)];

        for alg in [MaxentAlgorithm::Gis, MaxentAlgorithm::Iis] {
            let cfg = MaxentTrainConfig::new()
                .with_algorithm(alg)
                .with_max_iter(1000);
            let clf = MaxentClassifier::train_with_config(&train, &cfg).unwrap();
            for (fs, (ex, ey)) in test.iter().zip(expected) {
                let pdist = clf.prob_classify(fs).unwrap();
                assert!(
                    (pdist.prob(&"x".to_string()) - ex).abs() < 1e-2,
                    "alg={alg:?} got px={} expected {ex}",
                    pdist.prob(&"x".to_string())
                );
                assert!(
                    (pdist.prob(&"y".to_string()) - ey).abs() < 1e-2,
                    "alg={alg:?} got py={} expected {ey}",
                    pdist.prob(&"y".to_string())
                );
            }
        }
    }

    #[test]
    fn typed_maxent_encoding_matches_upstream_doctest() {
        let make_fs = |a: FeatureValue, b: FeatureValue, c: FeatureValue| -> FeatureSet {
            let mut fs = FeatureSet::new();
            fs.insert("a".to_string(), a);
            fs.insert("b".to_string(), b);
            fs.insert("c".to_string(), c);
            fs
        };
        let f = |v: f64| FeatureValue::Float(FiniteF64::new(v).unwrap());
        let train = vec![
            (
                make_fs(
                    FeatureValue::Int(1),
                    FeatureValue::Int(1),
                    FeatureValue::Int(1),
                ),
                "y".to_string(),
            ),
            (
                make_fs(
                    FeatureValue::Int(5),
                    FeatureValue::Int(5),
                    FeatureValue::Int(5),
                ),
                "x".to_string(),
            ),
            (make_fs(f(0.9), f(0.9), f(0.9)), "y".to_string()),
            (make_fs(f(5.5), f(5.4), f(5.3)), "x".to_string()),
            (
                make_fs(f(0.8), f(1.2), FeatureValue::Int(1)),
                "y".to_string(),
            ),
            (make_fs(f(5.1), f(4.9), f(5.2)), "x".to_string()),
        ];
        let test = vec![
            make_fs(FeatureValue::Int(1), f(0.8), f(1.2)),
            make_fs(f(5.2), f(5.1), FeatureValue::Int(5)),
        ];
        let enc =
            TypedMaxentFeatureEncoding::train(&train, 3, None, false, true, &NlpLimits::default())
                .unwrap();
        let clf = MaxentClassifier::train_with_encoding(
            &train,
            Arc::new(enc),
            &MaxentTrainConfig::default(),
        )
        .unwrap();
        assert_eq!(clf.classify_many(&test).unwrap(), vec!["y", "x"]);
    }

    #[test]
    fn positive_naive_bayes_matches_upstream_doctest() {
        let featurize = |sentence: &str| -> FeatureSet {
            let mut fs = FeatureSet::new();
            for w in sentence.to_lowercase().split_whitespace() {
                fs.insert(format!("contains({w})"), FeatureValue::Bool(true));
            }
            fs
        };
        let sports: Vec<FeatureSet> = [
            "The team dominated the game",
            "They lost the ball",
            "The game was intense",
            "The goalkeeper caught the ball",
            "The other team controlled the ball",
        ]
        .iter()
        .map(|s| featurize(s))
        .collect();
        let various: Vec<FeatureSet> = [
            "The President did not comment",
            "I lost the keys",
            "The team won the game",
            "Sara has two kids",
            "The ball went off the court",
            "They had the ball for the whole game",
            "The show is over",
        ]
        .iter()
        .map(|s| featurize(s))
        .collect();
        let clf = PositiveNaiveBayesClassifier::train(&sports, &various).unwrap();
        assert!(!clf.classify(&featurize("The cat is on the table")).unwrap());
        assert!(clf.classify(&featurize("My team lost the game")).unwrap());
    }

    #[test]
    fn maxent_encoder_decoder_round_trip_and_cwe93_security() {
        let mut mapping = BTreeMap::new();
        mapping.insert(
            (
                "wordlen".to_string(),
                FeatureValue::Int(7),
                "L1".to_string(),
            ),
            0,
        );
        mapping.insert(
            (
                "has(a)".to_string(),
                FeatureValue::Bool(true),
                "L1".to_string(),
            ),
            1,
        );
        mapping.insert(
            (
                "has(b)".to_string(),
                FeatureValue::Bool(false),
                "L2".to_string(),
            ),
            2,
        );
        mapping.insert(
            ("suffix".to_string(), FeatureValue::None, "L2".to_string()),
            3,
        );
        mapping.insert(
            ("count".to_string(), FeatureValue::Int(-3), "L1".to_string()),
            4,
        );
        mapping.insert(
            (
                "word".to_string(),
                FeatureValue::String("cat".to_string()),
                "L2".to_string(),
            ),
            5,
        );

        let encoding = BinaryMaxentFeatureEncoding::new(
            vec!["L1".to_string(), "L2".to_string()],
            mapping,
            false,
            true,
        )
        .unwrap();
        let weights = vec![0.5, -1.25, 0.75, 0.25, -0.5, 1.5, 0.1, -0.2];
        let tabs = MaxentEncoder::encode_tab_files(&weights, &encoding).unwrap();
        assert!(tabs.mapping_tab.contains("wordlen\t7\tL1\t0"));
        assert!(tabs.mapping_tab.contains("has(a)\trepr-True\tL1\t1"));
        assert!(tabs.mapping_tab.contains("suffix\trepr-None\tL2\t3"));
        assert!(tabs.mapping_tab.contains("count\trepr--3\tL1\t4"));

        let decoded = MaxentDecoder::decode_tab_files(&tabs, &NlpLimits::default()).unwrap();
        assert_eq!(decoded.weights(), &weights);
        assert_eq!(decoded.labels(), vec!["L1".to_string(), "L2".to_string()]);

        // CWE-93: tab and all 10 Unicode line-break code points must be refused.
        let bad_seps = [
            '\t', '\n', '\r', '\u{000B}', '\u{000C}', '\u{001C}', '\u{001D}', '\u{001E}',
            '\u{0085}', '\u{2028}', '\u{2029}',
        ];
        for sep in bad_seps {
            let bad_label = format!("L{sep}1");
            let mut m = BTreeMap::new();
            m.insert(
                (
                    "w".to_string(),
                    FeatureValue::String("x".to_string()),
                    bad_label.clone(),
                ),
                0,
            );
            let enc = BinaryMaxentFeatureEncoding::new(vec![bad_label], m, false, false).unwrap();
            assert!(
                matches!(
                    MaxentEncoder::encode_tab_files(&[0.5], &enc),
                    Err(NltkError::Serialization { .. })
                ),
                "separator U+{:04X} must be rejected",
                sep as u32
            );
        }

        // Non-finite weights must be rejected on decode.
        let mut bad_tabs = tabs.clone();
        bad_tabs.weights_txt = "0.5\nNaN\n0.75\n0.25\n-0.5\n1.5\n0.1\n-0.2".to_string();
        assert!(matches!(
            MaxentDecoder::decode_tab_files(&bad_tabs, &NlpLimits::default()),
            Err(NltkError::Serialization { .. })
        ));
    }

    #[test]
    fn save_and_load_maxent_params_sandbox_round_trip() {
        let tmp = std::env::temp_dir().join(format!("nltk_nlp_maxent_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let root = SafeRoot::new(&tmp).unwrap();

        let mut mapping = BTreeMap::new();
        mapping.insert(
            (
                "w".to_string(),
                FeatureValue::String("hi".to_string()),
                "A".to_string(),
            ),
            0,
        );
        let enc = BinaryMaxentFeatureEncoding::new(
            vec!["A".to_string(), "B".to_string()],
            mapping,
            false,
            true,
        )
        .unwrap();
        let weights = vec![1.0, 0.2, -0.3];

        // Path traversal must be refused before any write.
        assert!(matches!(
            save_maxent_params(&root, "../escape", &weights, &enc),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::PathTraversal,
                ..
            })
        ));

        let saved = save_maxent_params(&root, "model_tab", &weights, &enc).unwrap();
        assert!(saved.as_path().join("weights.txt").is_file());

        let finder = DataFinder::new(vec![tmp.clone()]);
        let loaded = load_maxent_params(&finder, "model_tab").unwrap();
        assert_eq!(loaded.weights(), &weights);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn conditional_live_shipped_maxent_and_crubadan_archives() {
        // DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
        let finder = {
            let env_dirs: Vec<PathBuf> = std::env::var_os("NLTK_DATA")
                .map(|val| {
                    std::env::split_paths(&val)
                        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                        .collect()
                })
                .unwrap_or_default();
            if !env_dirs.is_empty() {
                DataFinder::new(env_dirs)
            } else {
                let packages_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../../nltk-original/nltk_data/packages");
                if !packages_dir.is_dir() {
                    return;
                }
                DataFinder::new(vec![packages_dir])
            }
        };

        if finder
            .find("chunkers/maxent_ne_chunker_tab/english_ace_binary/")
            .is_ok()
        {
            let ne_clf = load_maxent_params(
                &finder,
                "chunkers/maxent_ne_chunker_tab/english_ace_binary/",
            )
            .unwrap();
            assert_eq!(ne_clf.weights().len(), 142_241);
            assert_eq!(ne_clf.labels().len(), 3);
        }

        if finder
            .find("taggers/maxent_treebank_pos_tagger_tab/english/")
            .is_ok()
        {
            let pos_clf =
                load_maxent_params(&finder, "taggers/maxent_treebank_pos_tagger_tab/english/")
                    .unwrap();
            assert_eq!(pos_clf.weights().len(), 203_123);
            assert_eq!(pos_clf.labels().len(), 46);
        }

        if finder.find("corpora/crubadan").is_ok() || finder.find("corpora/crubadan/").is_ok() {
            let tc = TextCat::load(&finder).unwrap();
            assert_eq!(tc.langs().len(), 437);
            assert_eq!(
                tc.guess_language("The quick brown fox jumps over the lazy dog.")
                    .unwrap(),
                Some("eng".to_string())
            );
            assert_eq!(tc.guess_language("").unwrap(), None);
            assert!(tc.guess_languages("").unwrap().is_empty());
            assert_eq!(
                tc.guess_languages("ent").unwrap(),
                vec!["cat".to_string(), "fra".to_string()]
            );
            assert_eq!(tc.guess_language("ent").unwrap(), None);
            assert_eq!(
                tc.guess_language("This is a short English sentence.")
                    .unwrap(),
                Some("sco".to_string())
            );
        }
    }

    #[test]
    fn textcat_from_profiles_and_util_helpers() {
        let mut en = FreqDist::new();
        en.increment_by("<th".to_string(), 100).unwrap();
        en.increment_by("the".to_string(), 90).unwrap();
        en.increment_by("he>".to_string(), 80).unwrap();

        let mut fr = FreqDist::new();
        fr.increment_by("<le".to_string(), 100).unwrap();
        fr.increment_by("le>".to_string(), 90).unwrap();
        fr.increment_by("es>".to_string(), 80).unwrap();

        let mut profiles = BTreeMap::new();
        profiles.insert("eng".to_string(), en);
        profiles.insert("fra".to_string(), fr);

        let tc = TextCat::from_profiles(profiles).unwrap();
        assert_eq!(tc.guess_language("the").unwrap(), Some("eng".to_string()));
        assert_eq!(tc.guess_language("le").unwrap(), Some("fra".to_string()));
        assert_eq!(tc.guess_language("").unwrap(), None);

        let train = doctest_train_data();
        let clf = NaiveBayesClassifier::train(&train).unwrap();
        assert_eq!(accuracy(&clf, &[]).unwrap(), 0.0);
        let acc = accuracy(&clf, &train).unwrap();
        assert!(acc > 0.5 && acc <= 1.0);
        let ll = log_likelihood(&clf, &train).unwrap();
        assert!(ll < 0.0 && ll.is_finite());
        assert!(log_likelihood(&clf, &[]).is_err());
    }
}
