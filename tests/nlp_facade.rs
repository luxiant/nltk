//! End-to-end integration tests for the top-level `nltk` facade (`classify`, `cluster`, `lm`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use nltk::classify::{
    BinaryMaxentFeatureEncoding, FeatureSet, FeatureValue, MaxentAlgorithm, MaxentDecoder,
    MaxentEncoder, MaxentTrainConfig, NlpLimits, load_maxent_params, save_maxent_params,
};
use nltk::cluster::{
    DistanceMetric, EmConfig, GaacConfig, KMeansConfig, VectorSpaceConfig, cosine_distance,
    euclidean_distance,
};
use nltk::data::DataFinder;
use nltk::lm::{
    AbsoluteDiscountingInterpolated, KneserNeyInterpolated, LanguageModel, Laplace, Lidstone, MLE,
    NEG_INF, NgramCounter, POS_INF, StupidBackoff, Vocabulary, VocabularyConfig,
    WittenBellInterpolated, padded_everygram_pipeline,
};
use nltk::pathsec::SafeRoot;
use nltk::probability::ProbDistI;
use nltk::{
    ClassifierI, ClusterI, ConditionalExponentialClassifier, DecisionTreeClassifier, EMClusterer,
    FreqDist, GAAClusterer, KMeansClusterer, MaxentClassifier, NaiveBayesClassifier, NltkError,
    PositiveNaiveBayesClassifier, TextCat,
};

fn build_abc(a: Option<i64>, b: i64, c: i64) -> FeatureSet {
    let mut fs = FeatureSet::new();
    match a {
        Some(v) => fs.insert("a".to_string(), FeatureValue::Int(v)),
        None => fs.insert("a".to_string(), FeatureValue::None),
    };
    fs.insert("b".to_string(), FeatureValue::Int(b));
    fs.insert("c".to_string(), FeatureValue::Int(c));
    fs
}

#[test]
fn classify_facade_end_to_end_and_root_convenience_non_collision() {
    let train = vec![
        (build_abc(Some(1), 1, 1), "y".to_string()),
        (build_abc(Some(1), 1, 1), "x".to_string()),
        (build_abc(Some(1), 1, 0), "y".to_string()),
        (build_abc(Some(0), 1, 1), "x".to_string()),
        (build_abc(Some(0), 1, 1), "y".to_string()),
        (build_abc(Some(0), 0, 1), "y".to_string()),
        (build_abc(Some(0), 1, 0), "x".to_string()),
        (build_abc(Some(0), 0, 0), "x".to_string()),
        (build_abc(Some(0), 1, 1), "y".to_string()),
        (build_abc(None, 1, 0), "x".to_string()),
    ];
    let test = vec![
        build_abc(Some(1), 0, 1),
        build_abc(Some(1), 0, 0),
        build_abc(Some(0), 1, 1),
        build_abc(Some(0), 1, 0),
    ];

    // NaiveBayesClassifier via crate root.
    let nb = NaiveBayesClassifier::train(&train).unwrap();
    assert_eq!(nb.classify_many(&test).unwrap(), vec!["y", "x", "y", "x"]);
    assert!(nltk::classify::accuracy(&nb, &train).unwrap() >= 0.7);
    assert!(nltk::classify::log_likelihood(&nb, &train).unwrap() < 0.0);

    // Confirm root `nltk::accuracy` (metrics::scores) still works without shadowing.
    assert_eq!(nltk::accuracy(&["a", "b"], &["a", "c"]).unwrap(), 0.5);

    // DecisionTreeClassifier via crate root.
    let dt_cfg = nltk::classify::DecisionTreeConfig::new()
        .with_entropy_cutoff(0.0)
        .with_support_cutoff(0);
    let dt = DecisionTreeClassifier::train_with_config(&train[..9], &dt_cfg).unwrap();
    assert_eq!(dt.classify_many(&test).unwrap(), vec!["y", "y", "y", "x"]);

    // MaxentClassifier (GIS and IIS) + ConditionalExponentialClassifier type alias.
    let gis_cfg = MaxentTrainConfig::new()
        .with_algorithm(MaxentAlgorithm::Gis)
        .with_max_iter(1000);
    let gis: ConditionalExponentialClassifier<String> =
        MaxentClassifier::train_with_config(&train, &gis_cfg).unwrap();
    let iis_cfg = MaxentTrainConfig::new()
        .with_algorithm(MaxentAlgorithm::Iis)
        .with_max_iter(1000);
    let iis = MaxentClassifier::train_with_config(&train, &iis_cfg).unwrap();
    for fs in &test {
        let pg = gis.prob_classify(fs).unwrap().prob(&"x".to_string());
        let pi = iis.prob_classify(fs).unwrap().prob(&"x".to_string());
        assert!((pg - pi).abs() < 1e-2);
    }

    // MaxentEncoder/MaxentDecoder round-trip through SafeRoot and DataFinder.
    let tmp = std::env::temp_dir().join(format!("nltk_facade_maxent_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let root = SafeRoot::new(&tmp).unwrap();

    let mut mapping = BTreeMap::new();
    mapping.insert(
        (
            "word".to_string(),
            FeatureValue::String("fox".to_string()),
            "pos".to_string(),
        ),
        0,
    );
    let enc = BinaryMaxentFeatureEncoding::new(
        vec!["pos".to_string(), "neg".to_string()],
        mapping,
        false,
        true,
    )
    .unwrap();
    let weights = vec![1.25, 0.3, -0.3];
    let tab_files = MaxentEncoder::encode_tab_files(&weights, &enc).unwrap();
    let mem_decoded = MaxentDecoder::decode_tab_files(&tab_files, &NlpLimits::default()).unwrap();
    assert_eq!(mem_decoded.weights(), &weights);

    let _saved_dir = save_maxent_params(&root, "exported_maxent", &weights, &enc).unwrap();
    let finder = DataFinder::new(vec![tmp.clone()]);
    let disk_decoded = load_maxent_params(&finder, "exported_maxent").unwrap();
    assert_eq!(disk_decoded.weights(), &weights);
    let _ = std::fs::remove_dir_all(&tmp);

    // PositiveNaiveBayesClassifier via crate root.
    let mut pos_fs = FeatureSet::new();
    pos_fs.insert("sport".to_string(), FeatureValue::Bool(true));
    let mut other_fs = FeatureSet::new();
    other_fs.insert("cat".to_string(), FeatureValue::Bool(true));
    let pnb =
        PositiveNaiveBayesClassifier::train(&[pos_fs.clone()], &[pos_fs.clone(), other_fs.clone()])
            .unwrap();
    assert!(pnb.classify(&pos_fs).unwrap());
    assert!(!pnb.classify(&other_fs).unwrap());

    // TextCat mock profiles + conditional real crubadan.zip check.
    let mut en = FreqDist::new();
    en.increment_by("<th".to_string(), 50).unwrap();
    en.increment_by("the".to_string(), 40).unwrap();
    let mut es = FreqDist::new();
    es.increment_by("<el".to_string(), 50).unwrap();
    es.increment_by("el>".to_string(), 40).unwrap();
    let mut profiles = BTreeMap::new();
    profiles.insert("eng".to_string(), en);
    profiles.insert("spa".to_string(), es);
    let tc = TextCat::from_profiles(profiles).unwrap();
    assert_eq!(tc.guess_language("the").unwrap(), Some("eng".to_string()));

    let packages =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nltk-original/nltk_data/packages");
    if packages.is_dir() {
        let live_finder = DataFinder::new(vec![packages]);
        if live_finder.find("corpora/crubadan").is_ok()
            || live_finder.find("corpora/crubadan/").is_ok()
        {
            let live_tc = TextCat::load(&live_finder).unwrap();
            assert_eq!(
                live_tc
                    .guess_language("The quick brown fox jumps over the lazy dog.")
                    .unwrap(),
                Some("eng".to_string())
            );
        }
    }
}

#[test]
fn cluster_facade_kmeans_gaac_em_and_svd() {
    assert!((euclidean_distance(&[0.0, 0.0], &[6.0, 8.0]).unwrap() - 10.0).abs() < 1e-12);
    assert!(cosine_distance(&[2.0, 0.0], &[4.0, 0.0]).unwrap().abs() < 1e-12);

    // KMeans determinism with explicit seed + SVD projection.
    let vectors = vec![
        vec![1.0, 1.0, 0.1],
        vec![1.2, 0.9, 0.1],
        vec![8.0, 9.0, 0.2],
        vec![8.5, 8.8, 0.2],
    ];
    let cfg = KMeansConfig::new(2)
        .with_repeats(3)
        .with_seed(99)
        .with_avoid_empty_clusters(true)
        .with_vector_space(VectorSpaceConfig::new().with_svd_dimensions(Some(2)));
    let mut km1 = KMeansClusterer::new(cfg.clone(), DistanceMetric::Euclidean).unwrap();
    let mut km2 = KMeansClusterer::new(cfg, DistanceMetric::Euclidean).unwrap();
    let a1 = km1.cluster(&vectors, true).unwrap().unwrap();
    let a2 = km2.cluster(&vectors, true).unwrap().unwrap();
    assert_eq!(a1, a2);
    assert_eq!(a1[0], a1[1]);
    assert_eq!(a1[2], a1[3]);
    assert_ne!(a1[0], a1[2]);

    // GAAC + Dendrogram + update_clusters.
    let mut gaac = GAAClusterer::new(GaacConfig::new(2)).unwrap();
    let g_assign = gaac.cluster(&vectors, true).unwrap().unwrap();
    assert_eq!(g_assign.len(), 4);
    let ascii = gaac.dendrogram().unwrap().format_ascii(None);
    assert!(ascii.contains('+'));
    gaac.update_clusters(3).unwrap();
    assert_eq!(gaac.num_clusters(), 3);

    // EM convergence and singular covariance rejection.
    let em_vecs = vec![vec![0.5, 0.5], vec![1.5, 0.5], vec![1.0, 3.0]];
    let mut em = EMClusterer::new(EmConfig::new(vec![vec![4.0, 2.0], vec![4.0, 2.01]])).unwrap();
    let em_assign = em.cluster(&em_vecs, true).unwrap().unwrap();
    assert_eq!(em_assign.len(), 3);
    let pdist = em.classification_probdist(&[1.0, 1.0]).unwrap();
    assert!((pdist.prob(&0) + pdist.prob(&1) - 1.0).abs() < 1e-9);

    let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    let mut bad_em = EMClusterer::new(
        EmConfig::new(vec![vec![0.0, 0.0], vec![1.0, 1.0]])
            .with_covariance_matrices(vec![singular.clone(), singular])
            .with_bias(0.0),
    )
    .unwrap();
    assert!(matches!(
        bad_em.cluster(&em_vecs, false),
        Err(NltkError::Domain { module, .. }) if module == "cluster"
    ));
}

#[test]
fn lm_facade_seven_models_and_seeded_generation() {
    let corpus = vec![vec!["a", "b", "c", "d"], vec!["e", "g", "a", "d", "b", "e"]];
    let (train, vocab_tokens) = padded_everygram_pipeline(3, &corpus).unwrap();
    let vocab = Vocabulary::from_tokens(
        vocab_tokens.iter().cloned(),
        VocabularyConfig::new().with_unk_cutoff(1),
    )
    .unwrap();
    assert!(vocab.len() >= 8);

    let mut mle = MLE::new(3).unwrap();
    mle.fit(&train, Some(&vocab_tokens)).unwrap();
    assert_eq!(mle.logscore("unseen", Some(&["a"])).unwrap(), NEG_INF);
    assert_eq!(
        mle.perplexity(&[vec!["a".to_string(), "unseen".to_string()]])
            .unwrap(),
        POS_INF
    );
    let gen1 = mle.generate(4, Some(&["<s>"]), 2026).unwrap();
    let gen2 = mle.generate(4, Some(&["<s>"]), 2026).unwrap();
    assert_eq!(gen1.len(), 4);
    assert_eq!(gen1, gen2);

    let mut lid = Lidstone::new(0.2, 3).unwrap();
    lid.fit(&train, Some(&vocab_tokens)).unwrap();
    assert!(lid.score("d", Some(&["b", "c"])).unwrap() > 0.0);

    let mut lap = Laplace::new(3).unwrap();
    lap.fit(&train, Some(&vocab_tokens)).unwrap();
    assert_eq!(lap.gamma(), 1.0);
    assert!(lap.score("d", Some(&["b", "c"])).unwrap() > 0.0);

    let mut sb = StupidBackoff::new(3).unwrap();
    sb.fit(&train, Some(&vocab_tokens)).unwrap();
    assert_eq!(sb.alpha(), 0.4);
    assert!(sb.score("d", Some(&["b", "c"])).unwrap() > 0.0);

    let mut wb = WittenBellInterpolated::new(3).unwrap();
    wb.fit(&train, Some(&vocab_tokens)).unwrap();
    assert!(wb.score("c", Some(&["a", "b"])).unwrap() > 0.0);

    let mut ad = AbsoluteDiscountingInterpolated::new(3).unwrap();
    ad.fit(&train, Some(&vocab_tokens)).unwrap();
    assert_eq!(ad.discount(), 0.75);
    assert!(ad.score("c", Some(&["a", "b"])).unwrap() > 0.0);

    let mut kn = KneserNeyInterpolated::new(3).unwrap();
    kn.fit(&train, Some(&vocab_tokens)).unwrap();
    assert_eq!(kn.discount(), 0.1);
    assert!(kn.score("c", Some(&["a", "b"])).unwrap() > 0.0);

    // NgramCounter CWE-770 guard via facade.
    let mut counter = NgramCounter::with_max_distinct_ngrams(3).unwrap();
    let too_many: Vec<Vec<String>> = (0..5).map(|i| vec![format!("t{i}")]).collect();
    assert!(counter.update(&[too_many]).is_err());
}
