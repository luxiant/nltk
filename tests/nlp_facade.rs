//! End-to-end integration tests for the top-level `nltk` facade (`classify`, `cluster`, `lm`,
//! `tbl`, `tag`, `sentiment`, `wsd`, `translate`, `text`, and recovered `tokenize` modules).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use nltk_resf::classify::{
    BinaryMaxentFeatureEncoding, FeatureSet, FeatureValue, MaxentAlgorithm, MaxentDecoder,
    MaxentEncoder, MaxentTrainConfig, NlpLimits, load_maxent_params, save_maxent_params,
};
use nltk_resf::cluster::{
    DistanceMetric, EmConfig, GaacConfig, KMeansConfig, VectorSpaceConfig, cosine_distance,
    euclidean_distance,
};
use nltk_resf::data::DataFinder;
use nltk_resf::lm::{
    AbsoluteDiscountingInterpolated, KneserNeyInterpolated, LanguageModel, Laplace, Lidstone, MLE,
    NEG_INF, NgramCounter, POS_INF, StupidBackoff, Vocabulary, VocabularyConfig,
    WittenBellInterpolated, padded_everygram_pipeline,
};
use nltk_resf::pathsec::SafeRoot;
use nltk_resf::probability::ProbDistI;
use nltk_resf::{
    AffixTagger, AlignedSent, Alignment, BigramTagger, BrillTagger, BrillTaggerTrainer,
    ClassifierBasedPOSTagger, ClassifierBasedTagger, ClassifierI, ClusterI, ConcordanceIndex,
    ConditionalExponentialClassifier, ContextIndex, DecisionTreeClassifier, DefaultTagger,
    EMClusterer, FreqDist, GAAClusterer, HiddenMarkovModelTagger, HiddenMarkovModelTrainer,
    IBMModel1, IBMModel2, IBMModel3, IBMModel4, IBMModel5, KMeansClusterer, MaxentClassifier,
    MultiClassifierI, NaiveBayesClassifier, NgramTagger, NltkError, PerceptronTagger, PhraseTable,
    PositiveNaiveBayesClassifier, RegexpTagger, SentimentAnalyzer, SentimentIntensityAnalyzer,
    StackDecoder, TaggerI, Text, TextCat, TextCollection, TnT, TokenSearcher, TokenizerI,
    TrigramTagger, UnigramTagger, lesk, map_tag, pos_tag, pos_tag_sents, str2tuple, tuple2str,
    untag,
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

// DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
fn live_nltk_data_finder() -> Option<DataFinder> {
    if let Some(val) = std::env::var_os("NLTK_DATA") {
        let dirs: Vec<PathBuf> = std::env::split_paths(&val)
            .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
            .collect();
        if !dirs.is_empty() {
            return Some(DataFinder::new(dirs));
        }
    }
    let sibling =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nltk-original/nltk_data/packages");
    if sibling.is_dir() {
        Some(DataFinder::new(vec![sibling]))
    } else {
        None
    }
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
    assert!(nltk_resf::classify::accuracy(&nb, &train).unwrap() >= 0.7);
    assert!(nltk_resf::classify::log_likelihood(&nb, &train).unwrap() < 0.0);

    // Confirm root `nltk_resf::accuracy` (metrics::scores) still works without shadowing.
    assert_eq!(nltk_resf::accuracy(&["a", "b"], &["a", "c"]).unwrap(), 0.5);

    // DecisionTreeClassifier via crate root.
    let dt_cfg = nltk_resf::classify::DecisionTreeConfig::new()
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

    if let Some(live_finder) = live_nltk_data_finder()
        && (live_finder.find("corpora/crubadan").is_ok()
            || live_finder.find("corpora/crubadan/").is_ok())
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

#[test]
fn tbl_and_tag_facade_end_to_end_pipeline_and_live_golden_parity() {
    // Verify root convenience re-exports compile and resolve cleanly without collisions.
    let _ = (
        std::any::type_name::<dyn MultiClassifierI<String>>(),
        std::any::type_name::<NgramTagger>(),
        std::any::type_name::<ClassifierBasedTagger>(),
        std::any::type_name::<BrillTagger>(),
        pos_tag as fn(&[&str], Option<&str>, &str) -> nltk_resf::Result<Vec<(String, String)>>,
        pos_tag_sents
            as fn(&[&[&str]], Option<&str>, &str) -> nltk_resf::Result<Vec<Vec<(String, String)>>>,
        map_tag as fn(&str, &str, &str) -> nltk_resf::Result<String>,
    );

    assert_eq!(
        str2tuple("bird/NN", "/"),
        ("bird".to_owned(), Some("NN".to_owned()))
    );
    assert_eq!(tuple2str("bird", Some("NN"), "/").unwrap(), "bird/NN");

    let mk = |pairs: &[(&str, &str)]| -> Vec<(String, Option<String>)> {
        pairs
            .iter()
            .map(|(w, t)| ((*w).to_owned(), Some((*t).to_owned())))
            .collect()
    };
    let train = vec![
        mk(&[
            ("the", "DT"),
            ("dog", "NN"),
            ("can", "MD"),
            ("run", "VB"),
            (".", "."),
        ]),
        mk(&[
            ("the", "DT"),
            ("cat", "NN"),
            ("can", "MD"),
            ("jump", "VB"),
            (".", "."),
        ]),
        mk(&[
            ("a", "DT"),
            ("fox", "NN"),
            ("to", "TO"),
            ("run", "VB"),
            (".", "."),
        ]),
        mk(&[
            ("a", "DT"),
            ("bird", "NN"),
            ("to", "TO"),
            ("fly", "VB"),
            (".", "."),
        ]),
    ];
    assert_eq!(untag(&train[0]), vec!["the", "dog", "can", "run", "."]);

    // 1. Sequential backoff chain via root re-exports.
    let def = Arc::new(DefaultTagger::new("NN"));
    let re_t = Arc::new(
        RegexpTagger::new(
            vec![
                (r"^(the|a)$".to_owned(), "DT".to_owned()),
                (r"^\.$".to_owned(), ".".to_owned()),
            ],
            Some(def),
        )
        .unwrap(),
    );
    let aff = Arc::new(AffixTagger::train(&train, Some(re_t.clone())).unwrap());
    let uni = Arc::new(UnigramTagger::train(&train, Some(aff), 0).unwrap());
    let bi = Arc::new(BigramTagger::train(&train, Some(uni), 0).unwrap());
    let tri = TrigramTagger::train(&train, Some(bi), 0).unwrap();
    assert!((tri.accuracy(&train).unwrap() - 1.0).abs() < 1e-12);

    // 2. ClassifierBasedPOSTagger via root re-export.
    let cb = ClassifierBasedPOSTagger::train(&train, None, None).unwrap();
    assert!(cb.accuracy(&train).unwrap() >= 0.8);

    // 3. TBL + BrillTaggerTrainer via nltk_resf::tbl and crate root.
    let f_prev_pos = nltk_resf::tbl::Feature::pos(vec![-1]).unwrap();
    let tpl = nltk_resf::tbl::Template::new(vec![f_prev_pos]).unwrap();
    assert_eq!(nltk_resf::tag::brill24().len(), 24);
    let trainer = BrillTaggerTrainer::new(re_t, vec![tpl]).unwrap();
    let brill = trainer.train(&train).unwrap();
    assert!(brill.accuracy(&train).unwrap() >= 0.8);
    let rule_str = brill.rules()[0].format(nltk_resf::tbl::RuleFormat::Str);
    assert!(rule_str.contains("->"));
    let errs = nltk_resf::tbl::error_list(&train, &train).unwrap();
    assert_eq!(errs.len(), 1);

    // 4. HMM + MutableProbDist via crate root and nltk_resf::tag::hmm.
    let hmm = HiddenMarkovModelTagger::train(&train).unwrap();
    assert!((hmm.accuracy(&train).unwrap() - 1.0).abs() < 1e-12);
    let hmm_trainer = HiddenMarkovModelTrainer::default();
    let hmm_sup = hmm_trainer.train_supervised(&train).unwrap();
    assert!((hmm_sup.accuracy(&train).unwrap() - 1.0).abs() < 1e-12);
    let mut mpd =
        nltk_resf::tag::MutableProbDist::from_prob_dist(hmm.priors().as_ref(), hmm.states(), true)
            .unwrap();
    assert!(mpd.max().is_some());
    mpd.update(&"DT".to_owned(), 0.99, false).unwrap();
    assert_eq!(mpd.max(), Some(&"DT".to_owned()));

    // 5. TnT via crate root.
    let mut tnt = TnT::new();
    tnt.train(&train).unwrap();
    assert!((tnt.accuracy(&train).unwrap() - 1.0).abs() < 1e-12);

    // 6. PerceptronTagger + Tier 1 pos_tag_with via facade.
    let p_cfg = nltk_resf::tag::PerceptronTrainConfig::new()
        .with_nr_iter(5)
        .with_seed(11);
    let pt = PerceptronTagger::train(&train, &p_cfg).unwrap();
    let tagged_sent =
        nltk_resf::tag::pos_tag_with(&pt, &["the", "dog", "can", "run", "."], "eng", None).unwrap();
    assert_eq!(tagged_sent.len(), 5);

    // 7. Conditional live golden parity against local nltk_data packages.
    if let Some(finder) = live_nltk_data_finder()
        && finder
            .find("taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.classes.json")
            .is_ok()
        && finder.find("taggers/universal_tagset/en-ptb.map").is_ok()
    {
        let tokens = [
            "John", "'s", "big", "idea", "is", "n't", "all", "that", "bad", ".",
        ];
        let univ =
            nltk_resf::tag::pos_tag_with_finder(&finder, &tokens, Some("universal"), "eng")
                .unwrap();
        let tags: Vec<&str> = univ.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(
            tags,
            vec![
                "NOUN", "PRT", "ADJ", "NOUN", "VERB", "ADV", "DET", "DET", "ADJ", "."
            ]
        );
        assert_eq!(
            nltk_resf::tag::map_tag_with_finder(&finder, "en-ptb", "universal", "VBZ").unwrap(),
            "VERB"
        );
    }
}

#[test]
fn sentiment_wsd_translate_text_and_recovered_tokenizers_facade_e2e_and_issue4044() {
    // Verify Issue #4044 isolation: top-level `nltk_resf::metrics` and `nltk_resf::translate::metrics` coexist.
    let aer = nltk_resf::translate::metrics::alignment_error_rate(
        &Alignment::from_pairs([(0, 0), (1, 1), (2, 2)]),
        &Alignment::from_pairs([(0, 0), (1, 2), (2, 1)]),
        None,
    )
    .unwrap();
    assert!((aer - (2.0 / 3.0)).abs() < 1e-12);
    assert_eq!(
        nltk_resf::metrics::accuracy(&["a", "b"], &["a", "c"]).unwrap(),
        0.5
    );

    // Verify all 17 new root re-exports resolve without shadowing.
    let _ = (
        std::any::type_name::<Text>(),
        std::any::type_name::<TextCollection>(),
        std::any::type_name::<ConcordanceIndex>(),
        std::any::type_name::<ContextIndex>(),
        std::any::type_name::<TokenSearcher>(),
        std::any::type_name::<SentimentIntensityAnalyzer>(),
        std::any::type_name::<SentimentAnalyzer>(),
        lesk as fn(
            &[&str],
            &str,
            Option<nltk_resf::corpus::wordnet::WordNetPos>,
            &str,
        ) -> nltk_resf::Result<Option<nltk_resf::corpus::wordnet::Synset>>,
        std::any::type_name::<AlignedSent>(),
        std::any::type_name::<Alignment>(),
        std::any::type_name::<PhraseTable>(),
        std::any::type_name::<IBMModel1>(),
        std::any::type_name::<IBMModel2>(),
        std::any::type_name::<IBMModel3>(),
        std::any::type_name::<IBMModel4>(),
        std::any::type_name::<IBMModel5>(),
        std::any::type_name::<StackDecoder>(),
    );

    // 1. Sentiment (VADER + util + SentimentAnalyzer).
    let sid =
        SentimentIntensityAnalyzer::from_lexicon_str("good\t1.9\t0.5\t[2]\r\nbad\t-2.5\t0.5\t[-2]")
            .unwrap();
    assert!(sid.polarity_scores("good!").compound > 0.4);
    assert!(sid.polarity_scores("bad!").compound < -0.5);
    let neg_marked =
        nltk_resf::sentiment::mark_negation(&["I", "did", "not", "like", "it", "."], false)
            .unwrap();
    assert_eq!(
        neg_marked,
        vec!["I", "did", "not", "like_NEG", "it_NEG", "."]
    );

    let mut sa = SentimentAnalyzer::new();
    sa.add_feat_extractor(|doc: &[&str]| {
        nltk_resf::sentiment::extract_unigram_feats(doc, &["great", "awful"], false)
    });
    let labeled = vec![
        (
            vec!["great".to_owned(), "film".to_owned()],
            "pos".to_owned(),
        ),
        (
            vec!["awful".to_owned(), "film".to_owned()],
            "neg".to_owned(),
        ),
    ];
    let feats = sa.apply_features_labeled(&labeled).unwrap();
    sa.train(NaiveBayesClassifier::train, &feats).unwrap();
    assert_eq!(sa.classify(&["great"]).unwrap(), "pos");

    // 2. Translate: IBMModel1..5, StackDecoder, phrase_extraction, BLEU, NIST, chrF, METEOR, GLEU, RIBES, Gale-Church.
    let mut bitext = vec![
        AlignedSent::from_slices(&["das", "haus"], &["the", "house"]),
        AlignedSent::from_slices(&["das", "buch"], &["the", "book"]),
        AlignedSent::from_slices(&["ein", "buch"], &["a", "book"]),
    ];
    let ibm1 = IBMModel1::train(&mut bitext, 3).unwrap();
    assert!(ibm1.prob("buch", Some("book")) > 0.5);
    let _ibm2 = IBMModel2::train(&mut bitext, 2).unwrap();
    let _ibm3 = IBMModel3::train(&mut bitext, 2).unwrap();
    let src_cls: BTreeMap<String, usize> = [("the", 0), ("a", 0), ("house", 1), ("book", 1)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    let trg_cls: BTreeMap<String, usize> = [("das", 0), ("ein", 0), ("haus", 1), ("buch", 1)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    let _ibm4 = IBMModel4::train(&mut bitext, 2, src_cls.clone(), trg_cls.clone()).unwrap();
    let _ibm5 = IBMModel5::train(&mut bitext, 2, src_cls, trg_cls).unwrap();

    let mut pt = PhraseTable::new();
    pt.add(vec!["das".into()], vec!["the".into()], 0.9_f64.ln())
        .unwrap();
    pt.add(vec!["buch".into()], vec!["book".into()], 0.9_f64.ln())
        .unwrap();
    let mut map_lm = nltk_resf::translate::MapLanguageModel::default();
    map_lm.insert(vec!["the".into()], 0.5_f64.ln()).unwrap();
    map_lm.insert(vec!["book".into()], 0.5_f64.ln()).unwrap();
    let decoder = StackDecoder::new(pt, Arc::new(map_lm)).unwrap();
    assert_eq!(
        decoder.translate(&["das", "buch"]).unwrap(),
        vec!["the", "book"]
    );

    let phrases =
        nltk_resf::translate::phrase_extraction("a b", "x y", &[(0, 0), (1, 1)], 0).unwrap();
    assert_eq!(phrases.len(), 3);

    let r = vec![
        "the".to_owned(),
        "cat".to_owned(),
        "sat".to_owned(),
        "on".to_owned(),
        "the".to_owned(),
        "mat".to_owned(),
    ];
    let h = r.clone();
    assert!(
        (nltk_resf::translate::sentence_bleu(
            std::slice::from_ref(&r),
            &h,
            &nltk_resf::translate::DEFAULT_BLEU_WEIGHTS,
            None,
            false
        )
        .unwrap()
            - 1.0)
            .abs()
            < 1e-9
    );
    assert!(nltk_resf::translate::sentence_nist(std::slice::from_ref(&r), &h, 5).unwrap() > 1.0);
    assert!(
        (nltk_resf::translate::sentence_chrf("the cat sat", "the cat sat", 1, 6, 3.0, true)
            .unwrap()
            - 1.0)
            .abs()
            < 1e-9
    );
    assert!(
        nltk_resf::translate::single_meteor_score(
            &["the", "cat"],
            &["the", "cat"],
            &nltk_resf::translate::MeteorOptions::new()
        )
        .unwrap()
            > 0.9
    );
    assert!(
        (nltk_resf::translate::sentence_gleu(std::slice::from_ref(&r), &h, 1, 4).unwrap() - 1.0)
            .abs()
            < 1e-9
    );
    assert!(
        (nltk_resf::translate::sentence_ribes(
            &[&["the", "cat", "sat"]],
            &["the", "cat", "sat"],
            0.25,
            0.10
        )
        .unwrap()
            - 1.0)
            .abs()
            < 1e-9
    );
    assert_eq!(
        nltk_resf::translate::align_blocks(
            &[5, 5],
            &[6, 6],
            &nltk_resf::translate::LanguageIndependent::default()
        )
        .unwrap(),
        vec![(0, 0), (1, 1)]
    );

    // 3. Text & TextCollection.
    let tokens: Vec<String> = "the cat sat on the mat . the dog sat on the rug ."
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let text = Text::new(tokens.clone()).unwrap();
    assert_eq!(text.concordance_list(&["sat"], 60, 5).unwrap().len(), 2);
    assert_eq!(text.findall("<the><.*><sat>").unwrap().len(), 2);
    assert_eq!(
        text.generate(6, None, 42).unwrap(),
        text.generate(6, None, 42).unwrap()
    );
    let tc = TextCollection::new(vec![tokens.clone(), vec!["mat".to_owned()]]).unwrap();
    assert!(tc.tf_idf("cat", &tokens).unwrap() > 0.0);

    // 4. Recovered tokenizers under `nltk_resf::tokenize`.
    let nist = nltk_resf::tokenize::NISTTokenizer::new().unwrap();
    assert_eq!(
        nist.tokenize("Good muffins cost $3.88.").unwrap(),
        vec!["Good", "muffins", "cost", "$", "3.88", "."]
    );
    let tt_doc = format!(
        "{}{}",
        "quantum mechanics electrons photons wave superposition interference atoms orbitals laser .\n\n".repeat(4),
        "medieval agriculture harvest wheat barley ploughman feudal manor village windmill .\n\n".repeat(4),
    );
    let tt = nltk_resf::tokenize::TextTilingTokenizer::new(
        nltk_resf::tokenize::TextTilingConfig::new()
            .with_w(8)
            .with_k(3),
    )
    .unwrap();
    assert_eq!(tt.tokenize(&tt_doc).unwrap().concat(), tt_doc);

    // 5. Conditional live golden parity against shipped local archives.
    if let Some(finder) = live_nltk_data_finder() {
        if finder
            .find("sentiment/vader_lexicon/vader_lexicon.txt")
            .is_ok()
        {
            let live_sid = SentimentIntensityAnalyzer::load(&finder).unwrap();
            assert_eq!(
                live_sid
                    .polarity_scores("VADER is smart, handsome, and funny.")
                    .compound,
                0.8316
            );
        }
        if finder.find("corpora/wordnet/index.noun").is_ok() {
            let sense = nltk_resf::wsd::lesk_with_finder(
                &finder,
                &[
                    "I", "went", "to", "the", "bank", "to", "deposit", "money", ".",
                ],
                "bank",
                Some(nltk_resf::corpus::wordnet::NOUN),
                "eng",
            )
            .unwrap()
            .unwrap();
            assert_eq!(sense.name(), "depository_financial_institution.n.01");
        }
        if finder.find("corpora/stopwords/english").is_ok() {
            let live_tt = nltk_resf::tokenize::TextTilingTokenizer::load(
                &finder,
                "english",
                nltk_resf::tokenize::TextTilingConfig::new()
                    .with_w(8)
                    .with_k(3),
            )
            .unwrap();
            assert_eq!(live_tt.tokenize(&tt_doc).unwrap().concat(), tt_doc);
        }
        if finder.find("misc/perluniprops/Number.txt").is_ok() {
            let live_nist = nltk_resf::tokenize::NISTTokenizer::load(&finder).unwrap();
            assert_eq!(
                live_nist
                    .international_tokenize("this is a foo\u{2604}sentence.", false)
                    .unwrap(),
                vec!["this", "is", "a", "foo", "\u{2604}", "sentence", "."]
            );
        }
    }
}
