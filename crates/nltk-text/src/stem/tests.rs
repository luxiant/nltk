#[cfg(test)]
mod suite {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::redos::RedosLimits;
    use nltk_resf_infra::{NltkError, SecurityErrorKind};

    use crate::stem::{
        ARLSTem, ARLSTem2, Cistem, DEFAULT_LANCASTER_MAX_WORD_LEN, ISRIStemmer, LancasterStemmer,
        PorterMode, PorterStemmer, RSLPStemmer, RegexpStemmer, SnowballLanguage, SnowballStemmer,
        StemmerI,
    };

    fn assert_send_sync<T: Send + Sync>() {}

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
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../nltk-original/nltk_data/packages");
        if sibling.is_dir() {
            Some(DataFinder::new(vec![sibling]))
        } else {
            None
        }
    }

    #[test]
    fn all_stemmers_are_send_and_sync() {
        assert_send_sync::<PorterStemmer>();
        assert_send_sync::<SnowballStemmer>();
        assert_send_sync::<LancasterStemmer>();
        assert_send_sync::<RegexpStemmer>();
        assert_send_sync::<ISRIStemmer>();
        assert_send_sync::<RSLPStemmer>();
        assert_send_sync::<Cistem>();
        assert_send_sync::<ARLSTem>();
        assert_send_sync::<ARLSTem2>();
    }

    #[test]
    fn porter_golden_modes_case_and_y_run_safety() {
        let stemmer = PorterStemmer::new();
        let plurals = [
            "caresses",
            "flies",
            "dies",
            "mules",
            "denied",
            "died",
            "agreed",
            "owned",
            "humbled",
            "sized",
            "meeting",
            "stating",
            "siezing",
            "itemization",
            "sensational",
            "traditional",
            "reference",
            "colonizer",
            "plotted",
        ];
        let got: Vec<String> = plurals.iter().map(|w| stemmer.stem(w).unwrap()).collect();
        assert_eq!(
            got.join(" "),
            "caress fli die mule deni die agre own humbl size meet state siez item sensat tradit refer colon plot"
        );
        assert_eq!(stemmer.stem("oed").unwrap(), "o");
        assert_eq!(stemmer.stem("On").unwrap(), "on");
        assert_eq!(stemmer.stem("I").unwrap(), "i");
        assert_eq!(stemmer.stem_with_case("I", false).unwrap(), "I");
        assert_eq!(stemmer.stem_with_case("Github", false).unwrap(), "Github");
        assert_eq!(stemmer.stem("News").unwrap(), "news");
        assert_eq!(stemmer.stem_with_case("News", false).unwrap(), "New");
        assert_eq!(stemmer.stem("Howe").unwrap(), "howe");
        assert_eq!(stemmer.stem_with_case("Howe", false).unwrap(), "How");
        assert_eq!(stemmer.stem("Sky").unwrap(), "sky");
        assert_eq!(stemmer.stem_with_case("Sky", false).unwrap(), "Ski");
        assert_eq!(stemmer.stem("syzygy").unwrap(), "syzygi");

        // Mode distinctions
        let orig = PorterStemmer::with_mode(PorterMode::OriginalAlgorithm);
        let martin = PorterStemmer::with_mode(PorterMode::MartinExtensions);
        assert_eq!(orig.stem("dies").unwrap(), "di");
        assert_eq!(martin.stem("dies").unwrap(), "di");
        assert_eq!(stemmer.stem("dies").unwrap(), "die");
        assert_eq!(orig.stem("generously").unwrap(), "gener");

        // CWE-674 / CWE-407 linear run on long 'y' token (with raised caller cap)
        let big = "y".repeat(50_000) + "ness";
        let res = PorterStemmer::new()
            .with_max_token_len(60_000)
            .stem(&big)
            .unwrap();
        assert!(!res.is_empty());

        // Default cap rejection
        let err = stemmer.stem(&"a".repeat(5000)).unwrap_err();
        assert!(matches!(err, NltkError::InvalidArgument { .. }));

        // Verify against full Martin Porter test vocabulary if read-only nltk_data is present.
        if let Some(finder) = live_nltk_data_finder()
            && finder
                .find("stemmers/porter_test/porter_vocabulary.txt")
                .is_ok()
        {
            let vocab = finder
                .load_text("stemmers/porter_test/porter_vocabulary.txt")
                .unwrap();
            let words: Vec<&str> = vocab.lines().collect();
            for (mode, file) in [
                (
                    PorterMode::OriginalAlgorithm,
                    "stemmers/porter_test/porter_original_output.txt",
                ),
                (
                    PorterMode::MartinExtensions,
                    "stemmers/porter_test/porter_martin_output.txt",
                ),
                (
                    PorterMode::NltkExtensions,
                    "stemmers/porter_test/porter_nltk_output.txt",
                ),
            ] {
                let expected = finder.load_text(file).unwrap();
                let st = PorterStemmer::with_mode(mode);
                for (w, exp) in words.iter().zip(expected.lines()) {
                    assert_eq!(
                        st.stem(w).unwrap(),
                        exp,
                        "Porter mismatch in {mode:?} for '{w}'"
                    );
                }
            }
        }
    }

    #[test]
    fn snowball_all_16_languages_golden_and_stopwords() {
        assert_eq!(SnowballStemmer::languages().len(), 16);
        for &lang in SnowballStemmer::languages() {
            let st = SnowballStemmer::new(lang);
            // CVE-2026-14597: empty string must never panic across all 16 languages.
            assert_eq!(st.stem("").unwrap(), "");
            assert_eq!(lang.as_str().parse::<SnowballLanguage>().unwrap(), lang);
        }

        let en = SnowballStemmer::new(SnowballLanguage::English);
        assert_eq!(en.stem("running").unwrap(), "run");
        assert_eq!(en.stem("generously").unwrap(), "generous");
        assert_eq!(en.stem("having").unwrap(), "have");
        assert_eq!(en.stem("y's").unwrap(), "y");

        let en_sw = SnowballStemmer::with_stopwords(
            SnowballLanguage::English,
            BTreeSet::from(["having".to_owned()]),
        );
        assert_eq!(en_sw.stem("having").unwrap(), "having");

        let porter = SnowballStemmer::new(SnowballLanguage::Porter);
        assert_eq!(porter.stem("generously").unwrap(), "gener");

        let de = SnowballStemmer::new(SnowballLanguage::German);
        assert_eq!(de.stem("Autobahnen").unwrap(), "autobahn");
        assert_eq!(de.stem("Schränke").unwrap(), "schrank");
        assert_eq!(de.stem("keinen").unwrap(), "kein");
        let de_sw = SnowballStemmer::with_stopwords(
            SnowballLanguage::German,
            BTreeSet::from(["keinen".to_owned()]),
        );
        assert_eq!(de_sw.stem("keinen").unwrap(), "keinen");

        let es = SnowballStemmer::new(SnowballLanguage::Spanish);
        assert_eq!(es.stem("Visionado").unwrap(), "vision");
        assert_eq!(es.stem("algue").unwrap(), "algu");
        assert_eq!(es.stem("constitucion").unwrap(), "constitu");
        assert_eq!(es.stem("resolucion").unwrap(), "resolu");

        let ru = SnowballStemmer::new(SnowballLanguage::Russian);
        assert_eq!(ru.stem("авантненькая").unwrap(), "авантненьк");

        let ar = SnowballStemmer::new(SnowballLanguage::Arabic);
        assert_eq!(ar.stem("الْعَرَبِــــــيَّة").unwrap(), "عرب");
        assert_eq!(ar.stem("العربية").unwrap(), "عرب");
        assert_eq!(ar.stem("فقالوا").unwrap(), "قال");
        assert_eq!(ar.stem("الطالبات").unwrap(), "طالب");
        assert_eq!(ar.stem("فالطالبات").unwrap(), "طالب");
        assert_eq!(ar.stem("والطالبات").unwrap(), "طالب");
        assert_eq!(ar.stem("الطالبون").unwrap(), "طالب");
        assert_eq!(ar.stem("الكلمات").unwrap(), "كلم");
        assert_eq!(ar.stem("اللذان").unwrap(), "اللذ");
        let ar_sw = SnowballStemmer::with_stopwords(
            SnowballLanguage::Arabic,
            BTreeSet::from(["اللذان".to_owned(), "من".to_owned()]),
        );
        assert_eq!(ar_sw.stem("اللذان").unwrap(), "اللذان");
        assert_eq!(ar_sw.stem("من").unwrap(), "من");

        // Additional language checks
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::French)
                .stem("continuellement")
                .unwrap(),
            "continuel"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Italian)
                .stem("abbandonata")
                .unwrap(),
            "abbandon"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Portuguese)
                .stem("conhecimentos")
                .unwrap(),
            "conhec"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Dutch)
                .stem("lichamelijk")
                .unwrap(),
            "licham"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Danish)
                .stem("indtager")
                .unwrap(),
            "indtag"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Norwegian)
                .stem("havet")
                .unwrap(),
            "hav"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Swedish)
                .stem("jakt")
                .unwrap(),
            "jakt"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Finnish)
                .stem("talossani")
                .unwrap(),
            "talo"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Hungarian)
                .stem("házakban")
                .unwrap(),
            "ház"
        );
        assert_eq!(
            SnowballStemmer::new(SnowballLanguage::Romanian)
                .stem("abilitate")
                .unwrap(),
            "abil"
        );
    }

    #[test]
    fn lancaster_default_custom_prefix_and_cycle_guard() {
        let st = LancasterStemmer::new();
        let cases = [
            ("maximum", "maxim"),
            ("presumably", "presum"),
            ("multiply", "multiply"),
            ("provision", "provid"),
            ("owed", "ow"),
            ("ear", "ear"),
            ("saying", "say"),
            ("crying", "cry"),
            ("cement", "cem"),
            ("nationalization", "nat"),
            ("happiness", "happy"),
            ("running", "run"),
            ("Stemming", "stem"),
            ("don't", "don't"),
        ];
        for (input, expected) in cases {
            assert_eq!(st.stem(input).unwrap(), expected, "Lancaster '{input}'");
        }

        let st_pre = LancasterStemmer::new().with_strip_prefix(true);
        assert_eq!(st_pre.stem("kilometer").unwrap(), "met");

        let custom = LancasterStemmer::with_rules(&["ssen4>", "s1t.", "ylb1>", "yl2>"]).unwrap();
        assert_eq!(custom.stem("ness").unwrap(), "nest");
        assert_eq!(custom.stem("goodness").unwrap(), "good");
        assert_eq!(custom.stem("possibly").unwrap(), "possibl");
        assert_eq!(custom.stem("really").unwrap(), "real");
        assert_eq!(custom.stem("cats").unwrap(), "catt");

        // Invalid custom rule -> Domain error
        let bad = LancasterStemmer::with_rules(&["BAD_RULE!"]);
        assert!(matches!(bad, Err(NltkError::Domain { module: "stem", .. })));

        // Cyclic custom rule -> bounded by max_iterations
        let cyclic = LancasterStemmer::with_rules(&["a1b>", "b1a>"])
            .unwrap()
            .with_max_iterations(16);
        let cyc_err = cyclic.stem("data").unwrap_err();
        assert!(matches!(cyc_err, NltkError::Domain { module: "stem", .. }));

        // CWE-770 length cap
        let too_long = "a".repeat(DEFAULT_LANCASTER_MAX_WORD_LEN + 1);
        assert!(matches!(
            st.stem(&too_long),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn regexp_stemmer_golden_and_redos_limits() {
        let st = RegexpStemmer::with_min(r"ing$|s$|e$|able$", 4).unwrap();
        assert_eq!(st.stem("cars").unwrap(), "car");
        assert_eq!(st.stem("mass").unwrap(), "mas");
        assert_eq!(st.stem("was").unwrap(), "was");
        assert_eq!(st.stem("bee").unwrap(), "bee");
        assert_eq!(st.stem("compute").unwrap(), "comput");
        assert_eq!(st.stem("advisable").unwrap(), "advis");

        // Linear automaton does not hang on classic backtracking ReDoS bait
        let hostile = RegexpStemmer::new(r"(a+)+$").unwrap();
        let bait = format!("{}!", "a".repeat(64));
        assert_eq!(hostile.stem(&bait).unwrap(), bait);

        // RedosLimits input cap propagates SecurityViolation
        let tight = RegexpStemmer::with_limits(
            r"ing$",
            0,
            RedosLimits {
                max_input_len: 16,
                ..RedosLimits::default()
            },
        )
        .unwrap();
        let err = tight.stem("abcdefghijklmnopqring").unwrap_err();
        assert!(matches!(
            err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexInputTooLarge,
                ..
            }
        ));
    }

    #[test]
    fn arabic_and_german_auxiliary_stemmers() {
        let cistem = Cistem::new();
        assert_eq!(cistem.stem("Speicherbehältern").unwrap(), "speicherbehalt");
        assert_eq!(
            cistem.segment("Speicherbehältern").unwrap(),
            ("speicherbehält".to_owned(), "ern".to_owned())
        );
        assert_eq!(cistem.stem("Grenzpostens").unwrap(), "grenzpost");
        assert_eq!(cistem.stem("Ausgefeiltere").unwrap(), "ausgefeilt");

        let cistem_ci = Cistem::new().with_case_insensitive(true);
        assert_eq!(
            cistem_ci.stem("Speicherbehältern").unwrap(),
            "speicherbehal"
        );
        assert_eq!(
            cistem_ci.segment("Grenzpostens").unwrap(),
            ("grenzpo".to_owned(), "stens".to_owned())
        );

        // CVE-2026-12868 linear time on 120k-char word (with raised cap)
        let big = "esn".repeat(40_000);
        let big_stem = Cistem::new()
            .with_max_token_len(150_000)
            .stem(&big)
            .unwrap();
        assert_eq!(big_stem, "esn");

        // ARLSTem & ARLSTem2
        assert_eq!(ARLSTem::new().stem("يعمل").unwrap(), "عمل");
        assert_eq!(ARLSTem2::new().stem("يعمل").unwrap(), "عمل");

        // ISRIStemmer
        let isri = ISRIStemmer::new();
        assert_eq!(isri.stem("حركات").unwrap(), "حرك");
        assert_eq!(isri.stem("العربية").unwrap(), "عرب");
        assert_eq!(isri.stem("يكون").unwrap(), "يكون"); // stopword preserved
    }

    #[test]
    fn rslp_from_rules_and_live_zip_compatibility() {
        // Minimal custom rules test
        let rslp = RSLPStemmer::from_rules(["\"s\"\t2\t\"\"\t*", "", "", "", "", "", ""]).unwrap();
        assert_eq!(rslp.stem("casas").unwrap(), "casa");
        assert_eq!(rslp.stem("").unwrap(), "");

        // Malformed rules -> Domain error
        let bad = RSLPStemmer::from_rules(["not_valid_row", "", "", "", "", "", ""]);
        assert!(matches!(bad, Err(NltkError::Domain { module: "stem", .. })));

        // Live read-only compatibility test against upstream rslp.zip when present.
        if let Some(finder) = live_nltk_data_finder()
            && finder.find("stemmers/rslp/step0.pt").is_ok()
        {
            let live = RSLPStemmer::load(&finder).unwrap();
            let text = "Clarissa risca com giz no quadro-negro a paisagem que os alunos devem copiar . Uma casinha de porta e janela , em cima duma coxilha .";
            let stemmed: Vec<String> = text
                .split_whitespace()
                .map(|tok| live.stem(tok).unwrap())
                .collect();
            assert_eq!(
                stemmed.join(" "),
                "clariss risc com giz no quadro-negr a pais que os alun dev copi . uma cas de port e janel , em cim dum coxilh ."
            );
        }
    }
}
