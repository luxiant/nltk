#[cfg(test)]
mod suite {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;
    use std::str::FromStr;
    use std::time::{SystemTime, UNIX_EPOCH};

    use nltk_resf_core::probability::{FreqDist, MLEProbDist};
    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::{NltkError, SecurityErrorKind};

    use crate::metrics::agreement::{AnnotationTask, MAX_AGREEMENT_LABELS};
    use crate::metrics::association::{
        BigramAssocMeasures, BigramContingency, QuadgramAssocMeasures, QuadgramContingency, SMALL,
        TrigramAssocMeasures, TrigramContingency,
    };
    use crate::metrics::confusionmatrix::{ConfusionMatrix, EvaluateOptions, PrettyFormatOptions};
    use crate::metrics::distance::{
        CustomDistance, DEFAULT_MAX_EDIT_DISTANCE_LEN, EditDistanceConfig, binary_distance,
        edit_distance, edit_distance_align, edit_distance_align_with_config,
        edit_distance_with_config, fractional_presence, interval_distance, jaccard_distance,
        jaro_similarity, jaro_similarity_with_max_len, jaro_winkler_similarity,
        jaro_winkler_similarity_with_max_len, masi_distance, presence,
    };
    use crate::metrics::paice::{Paice, get_words_from_dictionary};
    use crate::metrics::scores::{
        MAX_APPROXRAND_SHUFFLES, accuracy, approxrand, f_measure, log_likelihood, precision, recall,
    };
    use crate::metrics::segmentation::{
        MAX_GHD_INPUT_LEN, ghd, ghd_str, pk, pk_str, windowdiff, windowdiff_str,
    };
    use crate::metrics::spearman::{
        DEFAULT_RANK_GAP, ranks_from_scores, ranks_from_sequence, spearman_correlation,
    };

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected} (±{tol}), got {actual}"
        );
    }

    fn set_of<T: Ord>(items: impl IntoIterator<Item = T>) -> BTreeSet<T> {
        items.into_iter().collect()
    }

    #[test]
    fn distance_edit_align_set_custom_and_jaro_winkler_golden() {
        // Basic Levenshtein & Damerau-Levenshtein transpositions.
        assert_eq!(edit_distance("rain", "shine").unwrap(), 3);
        assert_eq!(
            edit_distance_with_config("ab", "ba", EditDistanceConfig::default()).unwrap(),
            2
        );
        assert_eq!(
            edit_distance_with_config(
                "ab",
                "ba",
                EditDistanceConfig::default().with_transpositions(true)
            )
            .unwrap(),
            1
        );
        // Issue #3017: substitution_cost > 2 prefers delete + insert (cost 2).
        assert_eq!(
            edit_distance_with_config(
                "a",
                "b",
                EditDistanceConfig::default().with_substitution_cost(5)
            )
            .unwrap(),
            2
        );

        // edit_distance_align golden parity (distance.py docstring).
        assert_eq!(
            edit_distance_align("rain", "shine").unwrap(),
            vec![(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (4, 5)]
        );
        assert_eq!(
            edit_distance_align("rain", "brainy").unwrap(),
            vec![(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6)]
        );
        assert_eq!(edit_distance_align("", "").unwrap(), vec![(0, 0)]);
        assert_eq!(
            edit_distance_align_with_config(
                "a",
                "b",
                EditDistanceConfig::default().with_substitution_cost(3)
            )
            .unwrap(),
            vec![(0, 0), (0, 1), (1, 1)]
        );

        // CVE-2026-12926 default max_len=2000 cap.
        let long_s = "a".repeat(DEFAULT_MAX_EDIT_DISTANCE_LEN + 1);
        assert!(matches!(
            edit_distance(&long_s, "a"),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            edit_distance_align(&long_s, "a"),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            jaro_similarity(&long_s, "a"),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(
            edit_distance_with_config(
                "abcd",
                "abce",
                EditDistanceConfig::default().with_max_len(4)
            )
            .is_ok()
        );
        assert!(jaro_similarity_with_max_len("abc", "abd", 2).is_err());

        // Set / scalar distances.
        assert_close(binary_distance(&"a", &"a"), 0.0, 1e-12);
        assert_close(binary_distance(&"a", &"b"), 1.0, 1e-12);
        assert_close(
            jaccard_distance(&set_of([1, 2]), &set_of([2, 3])),
            2.0 / 3.0,
            1e-12,
        );
        assert_close(
            jaccard_distance(&set_of::<i32>([]), &set_of::<i32>([])),
            0.0,
            1e-12,
        );

        // masi_distance: identical -> 0, subset -> 1 - (1/2)*(2/3) = 2/3, disjoint -> 1.
        assert_close(masi_distance(&set_of([1, 2]), &set_of([1, 2])), 0.0, 1e-12);
        assert_close(
            masi_distance(&set_of([1]), &set_of([1, 2])),
            1.0 - 0.5 * (2.0 / 3.0),
            1e-12,
        );
        assert_close(masi_distance(&set_of([1]), &set_of([2])), 1.0, 1e-12);
        assert_close(
            masi_distance(&set_of([1, 2]), &set_of([2, 3])),
            1.0 - (1.0 / 3.0) * (1.0 / 3.0),
            1e-12,
        );

        assert_close(interval_distance(2.0, 5.0).unwrap(), 9.0, 1e-12);
        assert!(interval_distance(f64::NAN, 1.0).is_err());

        assert_close(
            presence(&"a", &set_of(["a", "b"]), &set_of(["a"])),
            1.0,
            1e-12,
        );
        assert_close(
            presence(&"a", &set_of(["a", "b"]), &set_of(["b"])),
            0.0,
            1e-12,
        );
        assert_close(
            fractional_presence(&"a", &set_of(["a", "b"]), &set_of(["b"])).unwrap(),
            0.5,
            1e-12,
        );
        assert_close(
            fractional_presence(&"a", &set_of::<&str>([]), &set_of::<&str>([])).unwrap(),
            0.0,
            1e-12,
        );

        // CustomDistance: FromStr + DataFinder CWE-22 sandbox.
        let cd = CustomDistance::from_str("cat\tdog\t0.4\ncat\tcat\t0.0\n").unwrap();
        assert_close(cd.distance("cat", "dog").unwrap(), 0.4, 1e-12);
        assert_close(cd.distance("dog", "cat").unwrap(), 0.4, 1e-12);
        assert!(cd.distance("cat", "bird").is_err());

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("nltk_custom_dist_{nanos}"));
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("dists.tsv"), "x\ty\t0.25\n").unwrap();
        let finder = DataFinder::new(vec![tmp.clone()]);
        let loaded = CustomDistance::load(&finder, "dists.tsv").unwrap();
        assert_close(loaded.distance("y", "x").unwrap(), 0.25, 1e-12);
        assert!(matches!(
            CustomDistance::load(&finder, "../outside.tsv"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::PathTraversal,
                ..
            })
        ));
        let _ = fs::remove_dir_all(&tmp);

        // Jaro & Jaro-Winkler golden values (Winkler 1990 / NLTK distance.py doctests).
        assert_close(
            jaro_similarity("MARTHA", "MARHTA").unwrap(),
            17.0 / 18.0,
            1e-6,
        );
        assert_close(
            jaro_similarity("DWAYNE", "DUANE").unwrap(),
            0.8222222222,
            1e-6,
        );
        assert_close(
            jaro_similarity("DIXON", "DICKSONX").unwrap(),
            0.7666666667,
            1e-6,
        );
        assert_close(jaro_similarity("", "").unwrap(), 1.0, 1e-12);
        assert_close(jaro_similarity("", "a").unwrap(), 0.0, 1e-12);
        assert_close(jaro_similarity("a", "b").unwrap(), 0.0, 1e-12);

        assert_close(
            jaro_winkler_similarity("MARTHA", "MARHTA", 0.1, 4).unwrap(),
            0.9611111111,
            1e-6,
        );
        // Upstream doctest: max_l=100, p=0.1 allowed without hard cap on p*max_l, clamped to [0, 1].
        assert_close(
            jaro_winkler_similarity("TANYA", "TONYA", 0.1, 100).unwrap(),
            0.880,
            1e-3,
        );
        // Clamping when large p * prefix_len exceeds 1.0.
        assert_close(
            jaro_winkler_similarity_with_max_len("ABCDEFX", "ABCDEFY", 0.5, 10, 100).unwrap(),
            1.0,
            1e-12,
        );
        assert!(jaro_winkler_similarity("a", "b", -0.1, 4).is_err());
        assert!(jaro_winkler_similarity("a", "b", f64::NAN, 4).is_err());
    }

    #[test]
    fn scores_accuracy_prf_log_likelihood_and_approxrand_determinism() {
        assert_close(accuracy(&[1, 2, 3, 4], &[1, 2, 0, 4]).unwrap(), 0.75, 1e-12);
        assert!(accuracy(&[1, 2], &[1]).is_err());
        assert!(accuracy::<i32>(&[], &[]).is_err());

        let r = set_of(["a", "b", "c"]);
        let t = set_of(["b", "c", "d", "e"]);
        assert_close(precision(&r, &t).unwrap().unwrap(), 0.5, 1e-12);
        assert_close(recall(&r, &t).unwrap().unwrap(), 2.0 / 3.0, 1e-12);
        assert_close(f_measure(&r, &t, 0.5).unwrap().unwrap(), 4.0 / 7.0, 1e-12);

        assert_eq!(precision(&r, &set_of([])).unwrap(), None);
        assert_eq!(recall(&set_of([]), &t).unwrap(), None);
        assert_eq!(f_measure(&r, &set_of(["z"]), 0.5).unwrap(), Some(0.0));
        assert!(f_measure(&r, &t, 1.5).is_err());
        assert!(f_measure(&r, &t, f64::NAN).is_err());

        // scores::log_likelihood with MLEProbDist golden value.
        let mut fd = FreqDist::new();
        for tok in ["a", "a", "a", "b", "b", "c"] {
            fd.increment(tok.to_owned()).unwrap();
        }
        let mle = MLEProbDist::new(fd);
        let test_tokens = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let dists = [&mle, &mle, &mle];
        // log2(3/6) + log2(2/6) + log2(1/6) = -1 + (-1.5849625) + (-2.5849625) = -5.169925
        // average = -5.169925 / 3 = -1.7233083338
        assert_close(
            log_likelihood(&test_tokens, &dists).unwrap(),
            (0.5_f64.log2() + (1.0 / 3.0_f64).log2() + (1.0 / 6.0_f64).log2()) / 3.0,
            1e-9,
        );
        assert!(log_likelihood::<String, MLEProbDist<String>>(&[], &[]).is_err());
        assert!(log_likelihood(&test_tokens, &[&mle]).is_err());

        // approxrand determinism with SplitMix64 seed.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 11.0, 12.0, 13.0, 14.0];
        let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
        let r1 = approxrand(&a, &b, 500, 42, mean).unwrap();
        let r2 = approxrand(&a, &b, 500, 42, mean).unwrap();
        assert_eq!(r1, r2);
        assert!(r1.significance < 0.05);
        assert!(approxrand(&a, &b, 0, 42, mean).is_err());
        assert!(approxrand(&a, &b, MAX_APPROXRAND_SHUFFLES + 1, 42, mean).is_err());
    }

    #[test]
    fn confusion_matrix_golden_formatting_evaluate_and_sparse_security() {
        let reference = "DET NN VB DET JJ NN NN IN DET NN"
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let test = "DET VB VB DET NN NN NN IN DET NN"
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let cm = ConfusionMatrix::new(&reference, &test).unwrap();

        assert_eq!(cm.count(&"NN".to_owned(), &"NN".to_owned()), 3);
        assert_eq!(cm.count(&"NN".to_owned(), &"VB".to_owned()), 1);
        assert_eq!(cm.count(&"JJ".to_owned(), &"NN".to_owned()), 1);
        assert_close(cm.precision(&"NN".to_owned()), 3.0 / 4.0, 1e-12);
        assert_close(cm.recall(&"NN".to_owned()), 3.0 / 4.0, 1e-12);
        assert_close(
            cm.f_measure(&"NN".to_owned(), 0.5).unwrap(),
            3.0 / 4.0,
            1e-12,
        );

        let formatted = cm.pretty_format(PrettyFormatOptions::default());
        assert!(formatted.contains("DET"));
        assert!(formatted.contains("<3>"));

        let indexed = cm.pretty_format(PrettyFormatOptions::default().with_values_in_chart(false));
        assert!(indexed.contains("Value key:"));
        assert!(indexed.contains("1: DET"));
        assert!(cm.key().contains("Value key:"));

        let eval = cm.evaluate(EvaluateOptions::default()).unwrap();
        assert!(eval.contains("Tag | Prec.  | Recall | F-measure"));
        assert!(eval.contains("NN"));

        // CVE-2026-12839 sparse O(n) check: 5,000 completely distinct labels only store 5,000 cells.
        let big_ref: Vec<usize> = (0..5_000).collect();
        let big_test: Vec<usize> = (0..5_000).collect();
        let big_cm = ConfusionMatrix::new(&big_ref, &big_test).unwrap();
        assert_eq!(big_cm.non_zero_entries(), 5_000);
        assert_eq!(big_cm.total(), 5_000);
        assert_close(big_cm.precision(&4_999), 1.0, 1e-12);
    }

    #[test]
    fn agreement_artstein_poesio_disagreement_missing_values_and_caps() {
        // test_disagreement.py golden cases (test_easy, test_advanced).
        let easy = AnnotationTask::new([
            ("coder1", "dress1", "YES"),
            ("coder2", "dress1", "NO"),
            ("coder3", "dress1", "NO"),
            ("coder1", "dress2", "YES"),
            ("coder2", "dress2", "NO"),
            ("coder3", "dress3", "NO"),
        ])
        .unwrap();
        assert_close(easy.alpha().unwrap(), -1.0 / 3.0, 1e-6);

        let advanced_data = [
            ("A", "1", "1"),
            ("B", "1", "1"),
            ("D", "1", "1"),
            ("A", "2", "2"),
            ("B", "2", "2"),
            ("C", "2", "3"),
            ("D", "2", "2"),
            ("A", "3", "3"),
            ("B", "3", "3"),
            ("C", "3", "3"),
            ("D", "3", "3"),
            ("A", "4", "3"),
            ("B", "4", "3"),
            ("C", "4", "3"),
            ("D", "4", "3"),
            ("A", "5", "2"),
            ("B", "5", "2"),
            ("C", "5", "2"),
            ("D", "5", "2"),
            ("A", "6", "1"),
            ("B", "6", "2"),
            ("C", "6", "3"),
            ("D", "6", "4"),
            ("A", "7", "4"),
            ("B", "7", "4"),
            ("C", "7", "4"),
            ("D", "7", "4"),
            ("A", "8", "1"),
            ("B", "8", "1"),
            ("C", "8", "2"),
            ("D", "8", "1"),
            ("A", "9", "2"),
            ("B", "9", "2"),
            ("C", "9", "2"),
            ("D", "9", "2"),
            ("B", "10", "5"),
            ("C", "10", "5"),
            ("D", "10", "5"),
            ("C", "11", "1"),
            ("D", "11", "1"),
            ("C", "12", "3"),
        ];
        let adv = AnnotationTask::new(advanced_data).unwrap();
        assert_close(adv.alpha().unwrap(), 0.743421052632, 1e-6);

        // Two-coder balanced task for avg_Ao, pi, kappa, weighted_kappa parity.
        let two_coder = AnnotationTask::new([
            ("c1", "1", "a"),
            ("c1", "2", "b"),
            ("c1", "3", "c"),
            ("c1", "4", "c"),
            ("c1", "5", "b"),
            ("c1", "6", "c"),
            ("c1", "7", "a"),
            ("c1", "8", "b"),
            ("c1", "9", "c"),
            ("c1", "10", "a"),
            ("c2", "1", "a"),
            ("c2", "2", "b"),
            ("c2", "3", "c"),
            ("c2", "4", "c"),
            ("c2", "5", "b"),
            ("c2", "6", "a"),
            ("c2", "7", "a"),
            ("c2", "8", "b"),
            ("c2", "9", "c"),
            ("c2", "10", "c"),
        ])
        .unwrap();
        assert_close(two_coder.avg_Ao().unwrap(), 0.8, 1e-9);
        assert_close(two_coder.pi().unwrap(), 23.0 / 33.0, 1e-6);
        assert_close(two_coder.kappa().unwrap(), 23.0 / 33.0, 1e-6);
        assert_close(two_coder.weighted_kappa(1.0).unwrap(), 23.0 / 33.0, 1e-6);

        // Missing values filtering restores 1.0 agreement.
        let with_missing = AnnotationTask::with_missing_values(
            [
                ("c1", "1", "a"),
                ("c1", "2", "NA"),
                ("c2", "1", "a"),
                ("c2", "2", "b"),
            ],
            set_of(["NA"]),
        )
        .unwrap();
        assert_close(with_missing.alpha().unwrap(), 1.0, 1e-12);

        // Multilabel masi_distance custom metric (test_disagreement.py test_masi_multilabel_with_missing).
        let multi = AnnotationTask::with_distance(
            [
                ("1", 0, set_of(["a"])),
                ("1", 1, set_of(["a", "b"])),
                ("2", 0, set_of(["a"])),
                ("3", 1, set_of(["a", "b"])),
            ],
            masi_distance,
        )
        .unwrap();
        assert_close(multi.alpha().unwrap(), 1.0, 1e-12);

        // Insufficient coders -> Domain error.
        let single = AnnotationTask::new([("c1", "1", "a"), ("c1", "2", "b")]).unwrap();
        assert!(matches!(
            single.avg_Ao(),
            Err(NltkError::Domain {
                module: "metrics",
                ..
            })
        ));

        // CWE-407 label cap check.
        let too_many_labels = (0..=MAX_AGREEMENT_LABELS).map(|i| ("c1", i, i));
        assert!(matches!(
            AnnotationTask::new(too_many_labels),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Optional read-only Artstein & Poesio 200-line golden file verification.
        let ap_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../nltk-original/nltk/nltk/metrics/artstein_poesio_example.txt");
        if ap_path.is_file() {
            let content = fs::read_to_string(&ap_path).unwrap();
            let triples: Vec<(String, String, String)> = content
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| {
                    let mut it = l.split_whitespace();
                    (
                        it.next().unwrap().to_owned(),
                        it.next().unwrap().to_owned(),
                        it.next().unwrap().to_owned(),
                    )
                })
                .collect();
            let ap_task = AnnotationTask::new(triples).unwrap();
            assert_close(ap_task.avg_Ao().unwrap(), 0.88, 1e-6);
            assert_close(ap_task.pi().unwrap(), 0.7995322, 1e-5);
            assert_close(ap_task.S().unwrap(), 0.82, 1e-6);
            assert_close(ap_task.kappa().unwrap(), 121.0 / 151.0, 1e-6);
        }
    }

    #[test]
    fn segmentation_windowdiff_pk_and_ghd_golden_and_bounds() {
        let s1 = "000100000010";
        let s2 = "000010000100";
        let s3 = "100000010000";
        assert_close(windowdiff_str(s1, s1, 3, '1', false).unwrap(), 0.0, 1e-12);
        assert_close(windowdiff_str(s1, s2, 3, '1', false).unwrap(), 0.30, 1e-2);
        assert_close(windowdiff_str(s2, s3, 3, '1', false).unwrap(), 0.80, 1e-2);
        assert_close(
            windowdiff(&[0, 1, 0, 0], &[0, 1, 0, 0], 2, &1, true).unwrap(),
            0.0,
            1e-12,
        );

        // Upstream pk doctest: '0100'*100 vs '1'*400 -> 0.50, vs '0'*400 -> 0.50, vs self -> 0.00.
        let ref_pk = "0100".repeat(100);
        let all_ones = "1".repeat(400);
        let all_zeros = "0".repeat(400);
        assert_close(
            pk_str(&ref_pk, &all_ones, Some(2), '1').unwrap(),
            0.50,
            1e-2,
        );
        assert_close(
            pk_str(&ref_pk, &all_zeros, Some(2), '1').unwrap(),
            0.50,
            1e-2,
        );
        assert_close(pk_str(&ref_pk, &ref_pk, None, '1').unwrap(), 0.0, 1e-12);
        // Boundary-free CWE-369 guard.
        assert_close(pk_str("000000", "000000", None, '1').unwrap(), 0.0, 1e-12);
        assert_close(
            pk(&[0, 1, 0, 0], &[0, 1, 0, 0], Some(2), &1).unwrap(),
            0.0,
            1e-12,
        );

        // ghd golden cases (Kulyukin / segmentation.py doctests).
        assert_close(
            ghd_str("1100100000", "1100010000", 2.0, 2.0, 0.5, '1').unwrap(),
            0.5,
            1e-12,
        );
        assert_close(
            ghd_str("1100100000", "1100000001", 1.0, 1.0, 0.5, '1').unwrap(),
            2.0,
            1e-12,
        );
        assert_close(
            ghd_str("011", "110", 1.0, 1.0, 0.5, '1').unwrap(),
            1.0,
            1e-12,
        );
        assert_close(ghd_str("1", "0", 1.0, 1.0, 0.5, '1').unwrap(), 1.0, 1e-12);
        assert_close(
            ghd_str("111", "000", 1.0, 1.0, 0.5, '1').unwrap(),
            3.0,
            1e-12,
        );
        assert_close(
            ghd_str("000", "111", 1.0, 2.0, 0.5, '1').unwrap(),
            6.0,
            1e-12,
        );
        assert_close(
            ghd(&[1, 0, 0], &[0, 0, 1], 1.0, 1.0, 0.5, &1).unwrap(),
            1.0,
            1e-12,
        );

        // Bounds & validation.
        assert!(windowdiff_str("010", "010", 0, '1', false).is_err());
        assert!(windowdiff_str("010", "010", 4, '1', false).is_err());
        assert!(ghd_str("01", "01", -1.0, 1.0, 0.5, '1').is_err());
        let huge = "0".repeat(MAX_GHD_INPUT_LEN + 1);
        assert!(ghd_str(&huge, &huge, 1.0, 1.0, 0.5, '1').is_err());
    }

    #[test]
    fn spearman_and_paice_golden_parity() {
        let r1 = ranks_from_sequence(&["a", "b", "c", "d", "e"]);
        let r2 = ranks_from_sequence(&["a", "b", "c", "d", "e"]);
        let r3 = ranks_from_sequence(&["e", "d", "c", "b", "a"]);
        assert_close(spearman_correlation(&r1, &r2), 1.0, 1e-12);
        assert_close(spearman_correlation(&r1, &r3), -1.0, 1e-12);

        let scored = ranks_from_scores(&[("a", 10.0), ("b", 8.0), ("c", 2.0)], 5.0).unwrap();
        assert_eq!(scored["a"], 0);
        assert_eq!(scored["b"], 0);
        assert_eq!(scored["c"], 2);
        assert!(ranks_from_scores(&[("a", 1.0)], -1.0).is_err());
        assert!(ranks_from_scores(&[("a", f64::NAN)], DEFAULT_RANK_GAP).is_err());

        // Paice doctest golden values.
        let mut lemmas = BTreeMap::new();
        lemmas.insert(
            "kneel".to_owned(),
            vec!["kneel".to_owned(), "knelt".to_owned()],
        );
        lemmas.insert(
            "range".to_owned(),
            vec!["range".to_owned(), "ranged".to_owned()],
        );
        lemmas.insert(
            "ring".to_owned(),
            vec!["ring".to_owned(), "rang".to_owned(), "rung".to_owned()],
        );

        let mut stems = BTreeMap::new();
        stems.insert("kneel".to_owned(), vec!["kneel".to_owned()]);
        stems.insert("knelt".to_owned(), vec!["knelt".to_owned()]);
        stems.insert(
            "rang".to_owned(),
            vec!["range".to_owned(), "ranged".to_owned(), "rang".to_owned()],
        );
        stems.insert("ring".to_owned(), vec!["ring".to_owned()]);
        stems.insert("rung".to_owned(), vec!["rung".to_owned()]);

        let words = get_words_from_dictionary(&lemmas);
        assert_eq!(words.len(), 7);

        let p = Paice::new(&lemmas, &stems).unwrap();
        assert_close(p.gumt, 4.0, 1e-9);
        assert_close(p.gdmt, 5.0, 1e-9);
        assert_close(p.gwmt, 2.0, 1e-9);
        assert_close(p.gdnt, 16.0, 1e-9);
        assert_close(p.ui, 0.8, 1e-9);
        assert_close(p.oi, 0.125, 1e-9);
        assert_close(p.sw, 0.15625, 1e-9);
        assert_close(p.errt, 1.0, 1e-6);
    }

    #[test]
    fn association_bigram_trigram_quadgram_and_pure_rust_fisher_golden() {
        assert_close(SMALL, 1e-20, 1e-30);

        // Bigram contingency roundtrip & collocations.doctest golden values.
        let c = BigramContingency::from_marginals(10.0, (20.0, 30.0), 100.0).unwrap();
        assert_close(c.n_ii, 10.0, 1e-12);
        assert_close(c.n_io, 10.0, 1e-12);
        assert_close(c.n_oi, 20.0, 1e-12);
        assert_close(c.n_oo, 60.0, 1e-12);
        let (n_ii, (n_ix, n_xi), n_xx) = c.to_marginals();
        assert_close(n_ii, 10.0, 1e-12);
        assert_close(n_ix, 20.0, 1e-12);
        assert_close(n_xi, 30.0, 1e-12);
        assert_close(n_xx, 100.0, 1e-12);

        // Golden values from collocations.doctest:
        // (8, (15828, 4675), 14307668) -> chi_sq ≈ 1.54887, student_t > 0
        // (20, (42, 20), 14307668) -> pmi ≈ 18.38, likelihood_ratio high
        assert_close(
            BigramAssocMeasures::chi_sq(8.0, (15828.0, 4675.0), 14_307_668.0).unwrap(),
            1.54887,
            1e-3,
        );
        assert_close(
            BigramAssocMeasures::student_t(20.0, (42.0, 20.0), 14_307_668.0).unwrap(),
            4.47212,
            1e-3,
        );
        assert_close(
            BigramAssocMeasures::dice(10.0, (20.0, 30.0), 100.0).unwrap(),
            20.0 / 50.0,
            1e-12,
        );
        assert_close(
            BigramAssocMeasures::jaccard(10.0, (20.0, 30.0), 100.0).unwrap(),
            10.0 / 40.0,
            1e-12,
        );
        assert_close(
            BigramAssocMeasures::pmi(10.0, (20.0, 30.0), 100.0).unwrap(),
            (10.0 * 100.0 / 600.0_f64).log2(),
            1e-9,
        );
        assert!(BigramAssocMeasures::likelihood_ratio(10.0, (20.0, 30.0), 100.0).unwrap() > 0.0);
        assert!(BigramAssocMeasures::phi_sq(10.0, (20.0, 30.0), 100.0).unwrap() > 0.0);
        assert!(BigramAssocMeasures::mi_like(10.0, (20.0, 30.0), 100.0, 3.0).unwrap() > 0.0);
        assert!(
            BigramAssocMeasures::poisson_stirling(10.0, (20.0, 30.0), 100.0)
                .unwrap()
                .is_finite()
        );

        // Pure-Rust Fisher left-tail exact test on small 2x2 table:
        // [[1, 3], [3, 1]] -> row sums (4, 4), col sums (4, 4), N = 8.
        // P(X=0) = C(4,0)*C(4,4)/C(8,4) = 1/70
        // P(X=1) = C(4,1)*C(4,3)/C(8,4) = 16/70
        // P(X <= 1) = 17/70 ≈ 0.242857142857
        assert_close(
            BigramAssocMeasures::fisher(1.0, (4.0, 4.0), 8.0).unwrap(),
            17.0 / 70.0,
            1e-9,
        );

        // Bigram, Trigram & Quadgram contingency & likelihood_ratio golden values (test_metrics.py).
        assert_close(
            BigramAssocMeasures::likelihood_ratio(2.0, (4.0, 4.0), 20.0).unwrap(),
            2.4142743368419755,
            1e-8,
        );
        let tc =
            TrigramContingency::from_marginals(1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 2.0).unwrap();
        assert_eq!(tc.to_marginals().0, 1.0);
        assert_close(
            TrigramAssocMeasures::pmi(1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 8.0).unwrap(),
            6.0,
            1e-9,
        );
        assert_close(
            TrigramAssocMeasures::likelihood_ratio(1.0, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 2.0)
                .unwrap(),
            5.545177444479562,
            1e-8,
        );

        let qc = QuadgramContingency::from_marginals(
            1.0,
            (1.0, 1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0, 1.0),
            2.0,
        )
        .unwrap();
        assert_eq!(qc.to_marginals().0, 1.0);
        assert_close(
            QuadgramAssocMeasures::likelihood_ratio(
                1.0,
                (1.0, 1.0, 1.0, 1.0),
                (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
                (1.0, 1.0, 1.0, 1.0),
                2.0,
            )
            .unwrap(),
            8.317766166719343,
            1e-8,
        );

        // Inconsistent marginals (negative cell) rejected as InvalidArgument.
        assert!(matches!(
            BigramAssocMeasures::pmi(25.0, (20.0, 30.0), 100.0),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            BigramAssocMeasures::fisher(1.0, (4.0, 4.0), 0.0),
            Err(NltkError::InvalidArgument { .. })
        ));
    }
}
