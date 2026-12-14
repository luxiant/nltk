//! Part-of-speech taggers ([`TaggerI`], sequential backoff, Brill, HMM, TnT,
//! [`PerceptronTagger`]), stateless tagset mapping ([`TagsetMapping`], `map_tag*`), and
//! three-tier `pos_tag*` entry points.
//!
//! Mirrors Python `nltk.tag` with `Send + Sync` taggers, explicit backoff depth bounds,
//! deterministic `BTreeMap` tables, and non-pickle JSON weights for [`PerceptronTagger`].
//!
//! # Examples
//!
//! ```rust
//! use std::sync::Arc;
//! use nltk_resf_nlp::tag::{DefaultTagger, TaggerI, UnigramTagger};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let train = vec![vec![
//!     ("the".to_owned(), Some("DT".to_owned())),
//!     ("cat".to_owned(), Some("NN".to_owned())),
//! ]];
//! let tagger = UnigramTagger::train(&train, Some(Arc::new(DefaultTagger::new("UNK"))), 0)?;
//! let out = tagger.tag(&["the", "dog"])?;
//! assert_eq!(out[0].1.as_deref(), Some("DT"));
//! assert_eq!(out[1].1.as_deref(), Some("UNK"));
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod brill;
pub mod brill_trainer;
pub mod hmm;
pub mod mapping;
pub mod perceptron;
pub mod sequential;
pub mod tnt;
pub mod util;

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};

pub use api::{TagMetrics, TaggedToken, TaggerI};
pub use brill::{BrillTagger, BrillTrainStats, brill24, fntbl37, nltkdemo18, nltkdemo18plus};
pub use brill_trainer::{
    BrillTaggerTrainer, BrillTrainConfig, DEFAULT_BRILL_MAX_RULES, DEFAULT_BRILL_MIN_SCORE,
};
pub use hmm::{
    DEFAULT_HMM_BAUM_WELCH_MAX_ITER, DEFAULT_HMM_CONVERGENCE_LOGPROB, DEFAULT_HMM_LIDSTONE_GAMMA,
    DEFAULT_HMM_SEED, HiddenMarkovModelTagger, HiddenMarkovModelTrainer, HmmBaumWelchConfig,
    MutableProbDist,
};
pub use mapping::{
    DEFAULT_UNKNOWN_TAG, TagsetMapping, UNIVERSAL_TAGS, UNIVERSAL_UNKNOWN_TAG, map_tag,
    map_tag_with, map_tag_with_finder,
};
pub use perceptron::{
    AMBIGUITY_THRESHOLD, AveragedPerceptron, DEFAULT_PERCEPTRON_ITERATIONS,
    DEFAULT_PERCEPTRON_LANG, DEFAULT_PERCEPTRON_SEED, DEFAULT_PERCEPTRON_TAGGER_NAME, END_TOKENS,
    FREQUENCY_THRESHOLD, PerceptronModelFiles, PerceptronTagger, PerceptronTrainConfig,
    START_TOKENS,
};
pub use sequential::{
    AffixTagger, BackoffTagger, BigramTagger, ClassifierBasedPOSTagger, ClassifierBasedTagger,
    DEFAULT_AFFIX_LENGTH, DEFAULT_CONTEXT_CUTOFF, DEFAULT_MIN_STEM_LENGTH, DefaultTagger,
    FeatureDetector, NgramContext, NgramTagger, RegexpTagger, TrigramTagger, UnigramTagger,
};
pub use tnt::{
    DEFAULT_SENT_MARKS, DEFAULT_TNT_BEAM, DEFAULT_TNT_MAX_SUFFIX_LEN, DEFAULT_TNT_SUFFIX_MAX_FREQ,
    TNT_UNKNOWN_TAG, TnT, TnTConfig, basic_sent_chop,
};
pub use util::{str2tuple, tuple2str, untag, untag_refs};

/// Supported pretrained `pos_tag` language codes (`"eng"` and `"rus"`).
pub const SUPPORTED_POS_TAG_LANGUAGES: [&str; 2] = ["eng", "rus"];

fn validate_pos_tag_lang(lang: &str) -> Result<&'static str> {
    match lang {
        "eng" => Ok("en-ptb"),
        "rus" => Ok("ru-rnc-new"),
        other => Err(NltkError::invalid_argument(
            "lang",
            format!(
                "unsupported pos_tag language `{other}`; currently only `eng` and `rus` are supported"
            ),
        )),
    }
}

fn apply_tagset_mapping(
    tagged: Vec<(String, String)>,
    lang: &str,
    mapping: &TagsetMapping,
) -> Vec<(String, String)> {
    if lang == "rus" {
        tagged
            .into_iter()
            .map(|(tok, tag)| {
                let base = tag.split('=').next().unwrap_or(tag.as_str());
                let mapped = mapping.map(base).to_owned();
                (tok, mapped)
            })
            .collect()
    } else {
        tagged
            .into_iter()
            .map(|(tok, tag)| {
                let mapped = mapping.map(&tag).to_owned();
                (tok, mapped)
            })
            .collect()
    }
}

// DD:DQ-109 — Tier 1 stateless pos_tag reusing a caller-owned PerceptronTagger and optional TagsetMapping.
/// Tag a single tokenized sentence using a pre-loaded [`PerceptronTagger`] and optional
/// [`TagsetMapping`] (Tier 1 stateless entry point; zero global cache).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn pos_tag_with(
    tagger: &PerceptronTagger,
    tokens: &[&str],
    lang: &str,
    tagset_mapping: Option<&TagsetMapping>,
) -> Result<Vec<(String, String)>> {
    let _source_tagset = validate_pos_tag_lang(lang)?;
    let tagged = tagger.tag_tokens(tokens)?;
    match tagset_mapping {
        Some(mapping) => Ok(apply_tagset_mapping(tagged, lang, mapping)),
        None => Ok(tagged),
    }
}

// DD:DQ-109 — Tier 1 stateless pos_tag_sents reusing a caller-owned PerceptronTagger.
/// Tag multiple tokenized sentences using a pre-loaded [`PerceptronTagger`] and optional
/// [`TagsetMapping`] (Tier 1 stateless entry point).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn pos_tag_sents_with(
    tagger: &PerceptronTagger,
    sentences: &[&[&str]],
    lang: &str,
    tagset_mapping: Option<&TagsetMapping>,
) -> Result<Vec<Vec<(String, String)>>> {
    let _source_tagset = validate_pos_tag_lang(lang)?;
    let mut out = Vec::with_capacity(sentences.len());
    for &sent in sentences {
        out.push(pos_tag_with(tagger, sent, lang, tagset_mapping)?);
    }
    Ok(out)
}

// DD:DQ-109 — Tier 2 stateless pos_tag loading PerceptronTagger and TagsetMapping via injected DataFinder.
/// Tag a single tokenized sentence by loading the pretrained `averaged_perceptron_tagger_<lang>`
/// model (and optional `tagset` mapping) through `finder` (Tier 2 stateless entry point).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn pos_tag_with_finder(
    finder: &DataFinder,
    tokens: &[&str],
    tagset: Option<&str>,
    lang: &str,
) -> Result<Vec<(String, String)>> {
    let source_tagset = validate_pos_tag_lang(lang)?;
    let tagger = PerceptronTagger::load(finder, lang)?;
    let mapping = match tagset {
        Some(target) if !target.is_empty() => {
            Some(TagsetMapping::load(finder, source_tagset, target)?)
        }
        _ => None,
    };
    pos_tag_with(&tagger, tokens, lang, mapping.as_ref())
}

// DD:DQ-109 — Tier 2 stateless pos_tag_sents sharing a single load across all input sentences.
/// Tag multiple tokenized sentences by loading the pretrained model once through `finder`
/// (Tier 2 stateless entry point).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn pos_tag_sents_with_finder(
    finder: &DataFinder,
    sentences: &[&[&str]],
    tagset: Option<&str>,
    lang: &str,
) -> Result<Vec<Vec<(String, String)>>> {
    let source_tagset = validate_pos_tag_lang(lang)?;
    let tagger = PerceptronTagger::load(finder, lang)?;
    let mapping = match tagset {
        Some(target) if !target.is_empty() => {
            Some(TagsetMapping::load(finder, source_tagset, target)?)
        }
        _ => None,
    };
    pos_tag_sents_with(&tagger, sentences, lang, mapping.as_ref())
}

// DD:F-1 — Preserve Python NLTK top-level pos_tag convenience entry point without global cache.
// DD:DQ-109 — Tier 3 convenience pos_tag backed by DataFinder::from_env().
/// Tag a single tokenized sentence using `DataFinder::from_env()` (Tier 3 convenience entry point).
///
/// Supported languages are `"eng"` (Penn Treebank) and `"rus"` (Russian National Corpus).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn pos_tag(tokens: &[&str], tagset: Option<&str>, lang: &str) -> Result<Vec<(String, String)>> {
    let finder = DataFinder::from_env();
    pos_tag_with_finder(&finder, tokens, tagset, lang)
}

// DD:DQ-109 — Tier 3 convenience pos_tag_sents backed by DataFinder::from_env().
/// Tag multiple tokenized sentences using `DataFinder::from_env()` (Tier 3 convenience entry point).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn pos_tag_sents(
    sentences: &[&[&str]],
    tagset: Option<&str>,
    lang: &str,
) -> Result<Vec<Vec<(String, String)>>> {
    let finder = DataFinder::from_env();
    pos_tag_sents_with_finder(&finder, sentences, tagset, lang)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Arc;

    use nltk_resf_core::probability::{DictionaryProbDist, LidstoneProbDist, ProbDistI};
    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::pathsec::SafeRoot;
    use nltk_resf_infra::{NltkError, SecurityErrorKind};

    use super::*;
    use crate::limits::NlpLimits;
    use crate::tbl::{Feature, Template};

    fn tagged(pairs: &[(&str, &str)]) -> Vec<TaggedToken> {
        pairs
            .iter()
            .map(|(w, t)| ((*w).to_owned(), Some((*t).to_owned())))
            .collect()
    }

    // DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
    fn live_packages_finder() -> Option<DataFinder> {
        if let Some(val) = std::env::var_os("NLTK_DATA") {
            let dirs: Vec<PathBuf> = std::env::split_paths(&val)
                .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                .collect();
            if !dirs.is_empty() {
                return Some(DataFinder::new(dirs));
            }
        }
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../nltk-original/nltk_data/packages");
        if dir.is_dir() {
            Some(DataFinder::new(vec![dir]))
        } else {
            None
        }
    }

    #[test]
    fn util_reuses_str2tuple_tuple2str_and_untag() {
        assert_eq!(
            str2tuple("fly/NN", "/"),
            ("fly".to_owned(), Some("NN".to_owned()))
        );
        assert_eq!(str2tuple("bare", "/"), ("bare".to_owned(), None));
        assert_eq!(tuple2str("fly", Some("NN"), "/").unwrap(), "fly/NN");
        assert_eq!(tuple2str("bare", None, "/").unwrap(), "bare");
        let sent = tagged(&[("John", "NNP"), ("saw", "VBD"), ("Mary", "NNP")]);
        assert_eq!(untag(&sent), vec!["John", "saw", "Mary"]);
    }

    #[test]
    fn tagset_mapping_parses_trailing_tab_crlf_embedded_rus_and_rejects_traversal() {
        // Matches ru-rnc.map trailing tab on AD\tADV\t and CRLF.
        let tsv = "!\t.\r\nA\tADJ\r\nAD\tADV\t\r\nNN\tNOUN\r\n";
        let map = TagsetMapping::from_tsv("ru-rnc", "universal", tsv).unwrap();
        assert_eq!(map.map("AD"), "ADV");
        assert_eq!(map.map("NN"), "NOUN");
        assert_eq!(map.map("UNKNOWN_TAG"), "X");

        // Duplicate fine tag rejected.
        let dup = "NN\tNOUN\nNN\tVERB\n";
        assert!(matches!(
            TagsetMapping::from_tsv("dup", "universal", dup),
            Err(NltkError::Domain { module, .. }) if module == "tag"
        ));

        // Invalid universal coarse tag rejected.
        let bad_coarse = "NN\tNOT_UNIVERSAL\n";
        assert!(matches!(
            TagsetMapping::from_tsv("bad", "universal", bad_coarse),
            Err(NltkError::Domain { module, .. }) if module == "tag"
        ));

        // Embedded ru-rnc-new mapping requires no disk file.
        let empty_finder = DataFinder::new(Vec::new());
        let rus_map = TagsetMapping::load(&empty_finder, "ru-rnc-new", "universal").unwrap();
        assert_eq!(rus_map.map("S"), "NOUN");
        assert_eq!(rus_map.map("V"), "VERB");
        assert_eq!(rus_map.map("NONLEX"), ".");
        assert_eq!(rus_map.map("NOPE"), "X");

        // Identity mapping & non-universal fallback.
        let id_map = TagsetMapping::load(&empty_finder, "en-ptb", "en-ptb").unwrap();
        assert_eq!(id_map.map("NNP"), "NNP");
        let other_map = TagsetMapping::load(&empty_finder, "en-ptb", "custom").unwrap();
        assert_eq!(other_map.map("NNP"), "UNK");

        // Path traversal blocked before finder lookup.
        assert!(matches!(
            TagsetMapping::load(&empty_finder, "../etc/passwd", "universal"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::PathTraversal,
                ..
            })
        ));
    }

    #[test]
    fn sequential_backoff_chain_regexp_affix_ngram_and_classifier_taggers() {
        let train = vec![
            tagged(&[
                ("The", "DT"),
                ("dog", "NN"),
                ("runs", "VBZ"),
                ("quickly", "RB"),
            ]),
            tagged(&[
                ("The", "DT"),
                ("cat", "NN"),
                ("runs", "VBZ"),
                ("slowly", "RB"),
            ]),
            tagged(&[
                ("A", "DT"),
                ("bird", "NN"),
                ("sings", "VBZ"),
                ("loudly", "RB"),
            ]),
        ];

        // Default + Regexp (anchored start: r"(The|the|A|a|An|an)$" must NOT match "can").
        let default_t = Arc::new(DefaultTagger::new("NN"));
        let regexp_t = Arc::new(
            RegexpTagger::new(
                vec![
                    (r"^-?[0-9]+(\.[0-9]+)?$".to_owned(), "CD".to_owned()),
                    (r"(The|the|A|a|An|an)$".to_owned(), "AT".to_owned()),
                    (r".*ly$".to_owned(), "RB".to_owned()),
                    (r".*ing$".to_owned(), "VBG".to_owned()),
                ],
                Some(default_t.clone()),
            )
            .unwrap(),
        );
        let reg_out = regexp_t
            .tag(&["an", "can", "42", "happily", "running"])
            .unwrap();
        let reg_tags: Vec<Option<&str>> = reg_out.iter().map(|(_, t)| t.as_deref()).collect();
        assert_eq!(
            reg_tags,
            vec![Some("AT"), Some("NN"), Some("CD"), Some("RB"), Some("VBG")]
        );

        // Issue #1025: RegexpTagger supports > 100 patterns cleanly.
        let many_patterns: Vec<(String, String)> = (0..200)
            .map(|i| (format!("^{i}$"), "CD".to_owned()))
            .collect();
        let big_re = RegexpTagger::new(many_patterns, None).unwrap();
        assert_eq!(big_re.size(), 200);
        assert_eq!(big_re.tag(&["150"]).unwrap()[0].1.as_deref(), Some("CD"));

        // Affix + Unigram + Bigram + Trigram chain.
        let affix_t = Arc::new(AffixTagger::train(&train, Some(regexp_t.clone())).unwrap());
        let uni_t = Arc::new(UnigramTagger::train(&train, Some(affix_t), 0).unwrap());
        let bi_t = Arc::new(BigramTagger::train(&train, Some(uni_t), 0).unwrap());
        let tri_t = TrigramTagger::train(&train, Some(bi_t), 0).unwrap();
        assert!((tri_t.accuracy(&train).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(tri_t.accuracy(&[]).unwrap(), 0.0);

        // Unigram without backoff returns None for OOV and confusion maps None -> "None".
        let bare_uni = UnigramTagger::train(&train, None, 0).unwrap();
        let oov = bare_uni.tag(&["The", "unicorn"]).unwrap();
        assert_eq!(oov[0].1.as_deref(), Some("DT"));
        assert_eq!(oov[1].1, None);
        let gold_oov = vec![tagged(&[("The", "DT"), ("unicorn", "NN")])];
        let cm = bare_uni.confusion(&gold_oov).unwrap();
        assert_eq!(cm.count(&"NN".to_owned(), &"None".to_owned()), 1);
        let per_tag = bare_uni.evaluate_per_tag(&gold_oov, 0.5).unwrap();
        assert_eq!(per_tag["DT"].precision, 1.0);
        assert_eq!(per_tag["NN"].recall, 0.0);
        let table = bare_uni
            .format_evaluate_per_tag(&gold_oov, 0.5, None, false)
            .unwrap();
        assert!(table.contains("DT"));

        // Backoff depth limit enforcement.
        let strict = NlpLimits::default().with_max_backoff_depth(1);
        let depth_err = RegexpTagger::with_limits(
            vec![(".*".to_owned(), "NN".to_owned())],
            Some(default_t),
            Default::default(),
            strict,
        );
        assert!(matches!(depth_err, Err(NltkError::InvalidArgument { .. })));

        // ClassifierBasedPOSTagger.
        let cb_pos = ClassifierBasedPOSTagger::train(&train, None, None).unwrap();
        assert!(cb_pos.accuracy(&train).unwrap() >= 0.75);
        let feats = ClassifierBasedPOSTagger::feature_detector(
            &["The", "2026", "Fox", "runs", "..."],
            1,
            &[Some("DT".to_owned())],
        );
        assert_eq!(feats.len(), 13);
        assert_eq!(
            feats.get("shape"),
            Some(&crate::classify::FeatureValue::String("number".to_owned()))
        );
    }

    #[test]
    fn brill_presets_deterministic_trainer_and_statistics() {
        assert_eq!(nltkdemo18().len(), 18);
        assert_eq!(nltkdemo18plus().len(), 23);
        assert_eq!(fntbl37().len(), 37);
        assert_eq!(brill24().len(), 24);

        let corpus = vec![
            tagged(&[("the", "DT"), ("dog", "NN"), ("can", "MD"), ("run", "VB")]),
            tagged(&[("the", "DT"), ("cat", "NN"), ("can", "MD"), ("jump", "VB")]),
            tagged(&[("the", "DT"), ("fox", "NN"), ("can", "MD"), ("run", "VB")]),
            tagged(&[("a", "DT"), ("dog", "NN"), ("to", "TO"), ("run", "VB")]),
            tagged(&[("a", "DT"), ("cat", "NN"), ("to", "TO"), ("jump", "VB")]),
        ];

        let baseline: Arc<dyn TaggerI> = Arc::new(
            RegexpTagger::new(
                vec![
                    (r"^(the|a)$".to_owned(), "DT".to_owned()),
                    (r"^can$".to_owned(), "MD".to_owned()),
                    (r"^to$".to_owned(), "TO".to_owned()),
                    (r".*".to_owned(), "NN".to_owned()),
                ],
                None,
            )
            .unwrap(),
        );

        let templates = vec![
            Template::new(vec![Feature::pos(vec![-1]).unwrap()]).unwrap(),
            Template::new(vec![
                Feature::pos(vec![-1]).unwrap(),
                Feature::word(vec![0]).unwrap(),
            ])
            .unwrap(),
        ];

        let cfg = BrillTrainConfig::new().with_max_rules(5).with_min_score(2);
        let trainer = BrillTaggerTrainer::with_config(baseline, templates, cfg).unwrap();
        let brill1 = trainer.train(&corpus).unwrap();
        let brill2 = trainer.train(&corpus).unwrap();
        assert_eq!(brill1.rules(), brill2.rules());
        assert!(!brill1.rules().is_empty());
        assert!((brill1.accuracy(&corpus).unwrap() - 1.0).abs() < 1e-12);

        let stats_text = brill1.format_template_statistics(None, true).unwrap();
        assert!(stats_text.contains("TEMPLATE STATISTICS (TRAIN)"));
        assert!(stats_text.contains("000"));

        let sents: Vec<Vec<&str>> = corpus.iter().map(|s| untag_refs(s)).collect();
        let sent_refs: Vec<&[&str]> = sents.iter().map(Vec::as_slice).collect();
        let (_tagged, test_stats) = brill1.batch_tag_incremental(&sent_refs, &corpus).unwrap();
        assert_eq!(test_stats.final_errors, 0);
        let combined = brill1
            .format_template_statistics(Some(&test_stats), false)
            .unwrap();
        assert!(combined.contains("TEST AND TRAIN"));
    }

    #[test]
    fn mutable_prob_dist_fixes_upstream_max_bug() {
        let mut map = BTreeMap::new();
        map.insert("a".to_owned(), 0.2);
        map.insert("b".to_owned(), 0.5);
        map.insert("c".to_owned(), 0.3);
        let base = DictionaryProbDist::new(map, false, false).unwrap();
        let samples = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let mut mpd = MutableProbDist::from_prob_dist(&base, &samples, true).unwrap();
        // Python NLTK's MutableProbDist.max() erroneously returned "c" (last index).
        assert_eq!(mpd.max(), Some(&"b".to_owned()));
        assert!((mpd.prob(&"b".to_owned()) - 0.5).abs() < 1e-12);

        mpd.update(&"a".to_owned(), 0.7, false).unwrap();
        assert_eq!(mpd.max(), Some(&"a".to_owned()));
        assert!((mpd.prob(&"a".to_owned()) - 0.7).abs() < 1e-12);
        assert!(mpd.update(&"missing".to_owned(), 0.1, false).is_err());
    }

    #[test]
    fn hmm_matches_market_wikipedia_and_baum_welch_determinism() {
        // Huang et al. p. 381/385 Market HMM example from test_hmm.py.
        let market = HiddenMarkovModelTagger::from_matrices(
            vec!["bull".to_owned(), "bear".to_owned(), "static".to_owned()],
            vec!["up".to_owned(), "down".to_owned(), "unchanged".to_owned()],
            &[
                vec![0.6, 0.2, 0.2],
                vec![0.5, 0.3, 0.2],
                vec![0.4, 0.1, 0.5],
            ],
            &[
                vec![0.7, 0.1, 0.2],
                vec![0.1, 0.6, 0.3],
                vec![0.3, 0.3, 0.4],
            ],
            &[0.5, 0.2, 0.3],
        )
        .unwrap();

        let fp_log = market.forward_probability(&["up", "up"]).unwrap();
        let fp: Vec<Vec<f64>> = fp_log
            .iter()
            .map(|row| row.iter().map(|&lp| 2.0_f64.powf(lp)).collect())
            .collect();
        let expected = [[0.35, 0.02, 0.09], [0.1792, 0.0085, 0.0357]];
        for t in 0..2 {
            for s in 0..3 {
                assert!((fp[t][s] - expected[t][s]).abs() < 1e-6);
            }
        }
        assert_eq!(
            market.best_path(&["up", "up"]).unwrap(),
            vec!["bull", "bull"]
        );
        let h = market.entropy(&["up", "down", "up"]).unwrap();
        assert!(h > 0.0 && h.is_finite());
        let ph = market.point_entropy(&["up", "down", "up"]).unwrap();
        assert_eq!(ph.len(), 3);

        // Wikipedia forward-backward example from test_hmm.py.
        let wiki = HiddenMarkovModelTagger::from_matrices(
            vec!["rain".to_owned(), "no rain".to_owned()],
            vec!["umbrella".to_owned(), "no umbrella".to_owned()],
            &[vec![0.7, 0.3], vec![0.3, 0.7]],
            &[vec![0.9, 0.1], vec![0.2, 0.8]],
            &[0.5, 0.5],
        )
        .unwrap();
        let seq = [
            "umbrella",
            "umbrella",
            "no umbrella",
            "umbrella",
            "umbrella",
        ];
        let w_fp = wiki.forward_probability(&seq).unwrap();
        let expected_w_fp = [
            [0.8182, 0.1818],
            [0.8834, 0.1166],
            [0.1907, 0.8093],
            [0.7308, 0.2692],
            [0.8673, 0.1327],
        ];
        for t in 0..5 {
            let p0 = 2.0_f64.powf(w_fp[t][0]);
            let p1 = 2.0_f64.powf(w_fp[t][1]);
            let sum = p0 + p1;
            assert!((p0 / sum - expected_w_fp[t][0]).abs() < 1e-4);
            assert!((p1 / sum - expected_w_fp[t][1]).abs() < 1e-4);
        }
        let w_bp = wiki.backward_probability(&seq).unwrap();
        let expected_w_bp = [
            [0.5923, 0.4077],
            [0.3763, 0.6237],
            [0.6533, 0.3467],
            [0.6273, 0.3727],
            [0.5, 0.5],
        ];
        for t in 0..5 {
            let p0 = 2.0_f64.powf(w_bp[t][0]);
            let p1 = 2.0_f64.powf(w_bp[t][1]);
            let sum = p0 + p1;
            assert!((p0 / sum - expected_w_bp[t][0]).abs() < 1e-4);
            assert!((p1 / sum - expected_w_bp[t][1]).abs() < 1e-4);
        }

        // Supervised training with repeated unseen words (test_tag_repeated_unseen_word).
        let train = vec![
            tagged(&[("the", "DT"), ("dog", "NN"), ("runs", "VB")]),
            tagged(&[("a", "DT"), ("cat", "NN"), ("sleeps", "VB")]),
        ];
        let trainer = HiddenMarkovModelTrainer::default();
        let sup = trainer
            .train_supervised_with_estimator(&train, |fd, bins| {
                let d = LidstoneProbDist::new(fd.clone(), 0.1, Some(bins.max(fd.b()).max(1)))?;
                Ok(Arc::new(d) as Arc<dyn ProbDistI<String>>)
            })
            .unwrap();
        let tagged_unseen = sup.tag(&["the", "blorp", "blorp", "runs"]).unwrap();
        assert_eq!(tagged_unseen.len(), 4);

        // Seeded sampling & Baum-Welch determinism.
        let s1 = market.random_sample(42, 6).unwrap();
        let s2 = market.random_sample(42, 6).unwrap();
        assert_eq!(s1, s2);
        let unlabeled: Vec<Vec<String>> = (0..6)
            .map(|seed| {
                market
                    .random_sample(seed, 5)
                    .unwrap()
                    .into_iter()
                    .map(|(w, _)| w)
                    .collect()
            })
            .collect();
        let bw_trainer =
            HiddenMarkovModelTrainer::new(market.states().to_vec(), market.symbols().to_vec());
        let bw_cfg = HmmBaumWelchConfig::new()
            .with_seed(7)
            .with_max_iterations(25);
        let bw1 = bw_trainer.train_unsupervised(&unlabeled, &bw_cfg).unwrap();
        let bw2 = bw_trainer.train_unsupervised(&unlabeled, &bw_cfg).unwrap();
        assert_eq!(
            bw1.best_path(&["up", "down", "up"]).unwrap(),
            bw2.best_path(&["up", "down", "up"]).unwrap()
        );
    }

    #[test]
    fn tnt_deleted_interpolation_suffix_oov_order_invariance_and_segmentation() {
        let train = vec![
            tagged(&[("the", "DT"), ("cat", "NN"), ("ran", "VBD"), (".", ".")]),
            tagged(&[
                ("the", "DT"),
                ("running", "VBG"),
                ("dog", "NN"),
                ("barked", "VBD"),
                (".", "."),
            ]),
            tagged(&[
                ("Dianne", "NNP"),
                ("loves", "VBZ"),
                ("to", "TO"),
                ("hug", "VB"),
                (".", "."),
            ]),
            tagged(&[
                ("Pappy", "NNP"),
                ("is", "VBZ"),
                ("very", "RB"),
                ("loyal", "JJ"),
                (".", "."),
            ]),
        ];

        // Untrained tagger emits "Unk".
        let untrained = TnT::new();
        assert_eq!(
            untrained.tag(&["xyzzy"]).unwrap(),
            vec![("xyzzy".to_owned(), Some("Unk".to_owned()))]
        );

        // Empty training resets lambdas to (0, 0, 0).
        let mut empty_tnt = TnT::new();
        empty_tnt.train(&[]).unwrap();
        assert_eq!(empty_tnt.lambdas(), (0.0, 0.0, 0.0));

        // Normal training and sentence-order invariance.
        let mut t1 = TnT::new();
        t1.train(&train).unwrap();
        let (l1, l2, l3) = t1.lambdas();
        assert!((l1 + l2 + l3 - 1.0).abs() < 1e-12);
        for sent in &train {
            let words = untag_refs(sent);
            assert_eq!(t1.tag(&words).unwrap(), *sent);
        }

        let mut rev = train.clone();
        rev.reverse();
        let mut t2 = TnT::new();
        t2.train(&rev).unwrap();
        assert_eq!(t1.lambdas(), t2.lambdas());
        assert_eq!(t1.theta(), t2.theta());

        // Built-in suffix model on OOV-heavy sentence & segmented tagging.
        let oov = ["doodad", "watched", "friendo", "playing", "happily", "."];
        let oov1 = t1.tag(&oov).unwrap();
        let oov2 = t2.tag(&oov).unwrap();
        assert_eq!(oov1, oov2);
        assert_eq!(oov1.len(), 6);

        let multi = ["the", "cat", ".", "the", "dog", "."];
        assert_eq!(t1.tag_with_segment(&multi, true).unwrap().len(), 6);
        assert_eq!(basic_sent_chop(&multi, None).len(), 2);

        // External unk tagger override.
        let mut with_unk = TnT::with_config(
            TnTConfig::new().with_unk(Some(Arc::new(DefaultTagger::new("NONESUCH")))),
        )
        .unwrap();
        with_unk.train(&train).unwrap();
        assert_eq!(
            with_unk.tag(&["xyzzy"]).unwrap(),
            vec![("xyzzy".to_owned(), Some("NONESUCH".to_owned()))]
        );

        // Invalid beam N rejected.
        assert!(TnT::with_config(TnTConfig::new().with_beam_threshold(0)).is_err());
    }

    #[test]
    fn perceptron_train_save_load_roundtrip_and_security_guards() {
        let corpus = vec![
            tagged(&[
                ("today", "NN"),
                ("is", "VBZ"),
                ("good", "JJ"),
                ("day", "NN"),
            ]),
            tagged(&[("yes", "NNS"), ("it", "PRP"), ("beautiful", "JJ")]),
        ];
        let cfg = PerceptronTrainConfig::new().with_nr_iter(5).with_seed(42);
        let t1 = PerceptronTagger::train(&corpus, &cfg).unwrap();
        let t2 = PerceptronTagger::train(&corpus, &cfg).unwrap();
        assert_eq!(t1, t2);

        // Save via SafeRoot and reload via DataFinder.
        let tmp = std::env::temp_dir().join(format!("nltk_perceptron_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let root = SafeRoot::new(&tmp).unwrap();

        let _saved = t1
            .save_to_json(&root, "taggers/averaged_perceptron_tagger_eng", "eng")
            .unwrap();
        let finder = DataFinder::new(vec![tmp.clone()]);
        let loaded = PerceptronTagger::load(&finder, "eng").unwrap();
        assert_eq!(loaded.classes(), t1.classes());
        assert_eq!(
            loaded
                .tag_tokens(&["today", "is", "a", "beautiful", "day"])
                .unwrap(),
            t1.tag_tokens(&["today", "is", "a", "beautiful", "day"])
                .unwrap()
        );
        // Issue #2483: empty token string must never panic.
        let empty_tok_out = loaded.tag_tokens(&["", "is", "good"]).unwrap();
        assert_eq!(empty_tok_out.len(), 3);

        // Security: path traversal in lang or rel_dir is blocked.
        assert!(matches!(
            PerceptronTagger::load(&finder, "../evil"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::PathTraversal,
                ..
            })
        ));
        assert!(matches!(
            t1.save_to_json(&root, "../escape", "eng"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::PathTraversal,
                ..
            })
        ));
        assert!(matches!(
            pos_tag_with(&t1, &["hello"], "kor", None),
            Err(NltkError::InvalidArgument { .. })
        ));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn conditional_live_pretrained_perceptron_eng_rus_and_universal_tagset_golden_parity() {
        let Some(finder) = live_packages_finder() else {
            return;
        };

        // English pos_tag + universal tagset + Issue #2483 empty string + quick brown fox.
        if finder
            .find("taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.classes.json")
            .is_ok()
        {
            let eng_toks = [
                "John", "'s", "big", "idea", "is", "n't", "all", "that", "bad", ".",
            ];
            let eng_out = pos_tag_with_finder(&finder, &eng_toks, None, "eng").unwrap();
            let expected_eng: Vec<(String, String)> = [
                ("John", "NNP"),
                ("'s", "POS"),
                ("big", "JJ"),
                ("idea", "NN"),
                ("is", "VBZ"),
                ("n't", "RB"),
                ("all", "PDT"),
                ("that", "DT"),
                ("bad", "JJ"),
                (".", "."),
            ]
            .into_iter()
            .map(|(w, t)| (w.to_owned(), t.to_owned()))
            .collect();
            assert_eq!(eng_out, expected_eng);

            let eng_univ =
                pos_tag_with_finder(&finder, &eng_toks, Some("universal"), "eng").unwrap();
            let expected_univ: Vec<(String, String)> = [
                ("John", "NOUN"),
                ("'s", "PRT"),
                ("big", "ADJ"),
                ("idea", "NOUN"),
                ("is", "VERB"),
                ("n't", "ADV"),
                ("all", "DET"),
                ("that", "DET"),
                ("bad", "ADJ"),
                (".", "."),
            ]
            .into_iter()
            .map(|(w, t)| (w.to_owned(), t.to_owned()))
            .collect();
            assert_eq!(eng_univ, expected_univ);

            // Issue #2483 empty string token golden parity.
            let empty_out =
                pos_tag_with_finder(&finder, &["", "is", "a", "beautiful", "day"], None, "eng")
                    .unwrap();
            assert_eq!(
                empty_out,
                vec![
                    ("".to_owned(), "NN".to_owned()),
                    ("is".to_owned(), "VBZ".to_owned()),
                    ("a".to_owned(), "DT".to_owned()),
                    ("beautiful".to_owned(), "JJ".to_owned()),
                    ("day".to_owned(), "NN".to_owned()),
                ]
            );

            // PerceptronTagger doctest sentence.
            let pt = PerceptronTagger::load(&finder, "eng").unwrap();
            let fox = [
                "The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog",
            ];
            let fox_tags: Vec<String> = pt
                .tag_tokens(&fox)
                .unwrap()
                .into_iter()
                .map(|(_, t)| t)
                .collect();
            assert_eq!(
                fox_tags,
                vec!["DT", "JJ", "NN", "NN", "VBZ", "IN", "DT", "JJ", "NN"]
            );
        }

        // Russian pos_tag + embedded ru-rnc-new universal tagset.
        if finder
            .find("taggers/averaged_perceptron_tagger_rus/averaged_perceptron_tagger_rus.classes.json")
            .is_ok()
        {
            let rus_toks = [
                "Илья",
                "оторопел",
                "и",
                "дважды",
                "перечитал",
                "бумажку",
                ".",
            ];
            let rus_out = pos_tag_with_finder(&finder, &rus_toks, None, "rus").unwrap();
            let rus_tags: Vec<String> = rus_out.into_iter().map(|(_, t)| t).collect();
            assert_eq!(rus_tags, vec!["S", "V", "CONJ", "ADV", "V", "S", "NONLEX"]);

            let rus_univ =
                pos_tag_with_finder(&finder, &rus_toks, Some("universal"), "rus").unwrap();
            let rus_univ_tags: Vec<String> = rus_univ.into_iter().map(|(_, t)| t).collect();
            assert_eq!(
                rus_univ_tags,
                vec!["NOUN", "VERB", "CONJ", "ADV", "VERB", "NOUN", "."]
            );
        }

        // universal_tagset.zip map_tag_with_finder golden checks.
        if finder.find("taggers/universal_tagset/en-ptb.map").is_ok() {
            assert_eq!(
                map_tag_with_finder(&finder, "en-ptb", "universal", "VBZ").unwrap(),
                "VERB"
            );
            assert_eq!(
                map_tag_with_finder(&finder, "wsj", "universal", "``").unwrap(),
                "."
            );
            assert_eq!(
                map_tag_with_finder(&finder, "ru-rnc", "universal", "AD").unwrap(),
                "ADV"
            );
        }
    }
}
