//! End-to-end integration tests for the `nltk_resf::corpus` top-level facade (layer 3).

use std::fs;
use std::path::{Path, PathBuf};

use nltk_resf::collections::{LazyMap, LazySequence, LazySubsequence};
use nltk_resf::corpus;
use nltk_resf::corpus::reader::{
    BracketParseCorpusReader, CategorizedCorpusReader, CorpusFilter, CorpusReader, CorpusRoot,
    DependencyCorpusReader, FileIdSpec, XMLCorpusReader,
};
use nltk_resf::data::DataFinder;
use nltk_resf::grammar::Nonterminal;
use nltk_resf::{NltkError, SecurityErrorKind, induce_pcfg};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nltk_corpus_facade_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nltk-original/nltk_data/packages");
    if sibling.is_dir() {
        Some(DataFinder::new(vec![sibling]))
    } else {
        None
    }
}

fn has_corpus(finder: &DataFinder, resource: &str) -> bool {
    finder.find(resource).is_ok() || finder.find(&format!("{resource}/")).is_ok()
}

#[test]
fn facade_e2e_bracket_parse_to_pcfg_and_dependency_to_tree_and_lazy_view() {
    let base = temp_dir("e2e_pipeline");

    // 1. BracketParse -> Tree -> productions() -> induce_pcfg.
    let tb_dir = base.join("corpora/treebank/combined");
    fs::create_dir_all(&tb_dir).unwrap();
    fs::write(
        tb_dir.join("wsj_0001.mrg"),
        "( (S (NP (DT the) (NN dog)) (VP (VBD barked))) )\n( (S (NP (DT a) (NN cat)) (VP (VBD slept))) )\n",
    )
    .unwrap();

    let finder = DataFinder::new(vec![base.clone()]);
    let tb = corpus::treebank_with_finder(&finder).unwrap();
    let parsed_view = tb.parsed_sents_view(None).unwrap();
    assert_eq!(parsed_view.len(), 2);

    // Compose CorpusView with LazySubsequence + LazyMap.
    let sub = LazySubsequence::new(parsed_view.clone(), 0, 2);
    let root_labels: Vec<String> = LazyMap::new(sub, |t| t.label().clone()).iter().collect();
    assert_eq!(root_labels, vec!["S", "S"]);

    let mut all_prods = Vec::new();
    for tree in parsed_view.as_slice() {
        all_prods.extend(tree.productions());
    }
    let pcfg = induce_pcfg(Nonterminal::new("S").unwrap(), &all_prods).unwrap();
    assert!(!pcfg.productions().is_empty());

    // 2. DependencyCorpusReader -> DependencyGraph -> to_tree().
    let dep_dir = base.join("corpora/dependency_treebank");
    fs::create_dir_all(&dep_dir).unwrap();
    fs::write(
        dep_dir.join("wsj_0001.dp"),
        "The\tDT\t2\ndog\tNN\t3\nbarked\tVBD\t0\n",
    )
    .unwrap();
    let dep_reader = corpus::dependency_treebank_with_finder(&finder).unwrap();
    let graphs = dep_reader.parsed_sents(None).unwrap();
    assert_eq!(graphs.len(), 1);
    assert_eq!(graphs[0].to_tree().unwrap().label(), "barked");

    // 3. Direct reader construction + security blocks (XXE and traversal).
    let xml_dir = base.join("xml");
    fs::create_dir_all(&xml_dir).unwrap();
    fs::write(
        xml_dir.join("evil.xml"),
        r#"<!DOCTYPE x [<!ENTITY a "boom">]><root>&a;</root>"#,
    )
    .unwrap();
    let xml_reader = XMLCorpusReader::new(
        CorpusRoot::from_dir(&xml_dir).unwrap(),
        FileIdSpec::list(["evil.xml"]),
    )
    .unwrap();
    assert!(matches!(
        xml_reader.xml(None),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::UnsafeXml,
            ..
        })
    ));

    let direct_dep = DependencyCorpusReader::new(
        CorpusRoot::from_dir(&dep_dir).unwrap(),
        FileIdSpec::pattern(r".*\.dp"),
    )
    .unwrap();
    assert!(matches!(
        direct_dep.raw(Some(&["../../etc/passwd"])),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::PathTraversal,
            ..
        })
    ));

    // Also verify BracketParseCorpusReader direct construction.
    let direct_bp = BracketParseCorpusReader::new(
        CorpusRoot::from_dir(&tb_dir).unwrap(),
        FileIdSpec::pattern(r"wsj_.*\.mrg"),
    )
    .unwrap();
    assert_eq!(direct_bp.words(None).unwrap().len(), 6);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn facade_e2e_loads_real_zip_corpora_transparently_when_available() {
    let Some(finder) = live_nltk_data_finder() else {
        return;
    };

    if has_corpus(&finder, "corpora/brown") {
        let brown = corpus::brown_with_finder(&finder).unwrap();
        assert_eq!(brown.categories(Some(&["ca01"])).unwrap(), vec!["news"]);
        assert_eq!(
            brown.words(CorpusFilter::FileIds(&["ca01"])).unwrap()[0],
            "The"
        );
    }

    if has_corpus(&finder, "corpora/reuters") {
        let reuters = corpus::reuters_with_finder(&finder).unwrap();
        assert_eq!(
            reuters.categories(Some(&["training/9865"])).unwrap(),
            vec!["barley", "corn", "grain", "wheat"]
        );
    }

    if has_corpus(&finder, "corpora/shakespeare") {
        let shakespeare = corpus::shakespeare_with_finder(&finder).unwrap();
        let hamlet = shakespeare.xml(Some("hamlet.xml")).unwrap();
        assert_eq!(
            hamlet.find("TITLE").unwrap().text_content(),
            "The Tragedy of Hamlet, Prince of Denmark"
        );
    }

    if has_corpus(&finder, "corpora/knbc") {
        let knbc = corpus::knbc_with_finder(&finder).unwrap();
        let first = knbc.fileids()[0].clone();
        assert_eq!(knbc.sents(Some(&[first.as_str()])).unwrap()[0].len(), 9);
    }
}

#[test]
fn facade_e2e_wordnet_lemmatizer_and_structured_lexical_readers() {
    use nltk_resf::WordNetLemmatizer;
    use nltk_resf::corpus::reader::{
        FrameNetCorpusReader, PropBankCorpusReader, SemcorCorpusReader, SemcorTagMode,
        SentiWordNetCorpusReader, VerbNetCorpusReader,
    };
    use nltk_resf::corpus::wordnet::{NOUN, WordNetCorpusReader, WordNetICCorpusReader};
    use nltk_resf::stem::WordNetLemmatizer as StemWordNetLemmatizer;

    let base = temp_dir("corpus2_facade");

    // 1. Mini WordNet + WordNetLemmatizer via both nltk_resf::WordNetLemmatizer and nltk_resf::stem::WordNetLemmatizer.
    let wn_dir = base.join("corpora/wordnet");
    fs::create_dir_all(&wn_dir).unwrap();
    fs::write(
        wn_dir.join("lexnames"),
        "00 noun.Tops 1\n01 noun.animal 1\n",
    )
    .unwrap();
    fs::write(
        wn_dir.join("data.noun"),
        concat!(
            "  WordNet 3.0 Copyright\n",
            "00001000 00 n 01 entity 0 001 ~ 00002000 n 0000 | root\n",
            "00002000 01 n 01 dog 0 001 @ 00001000 n 0000 | canine\n",
        ),
    )
    .unwrap();
    fs::write(
        wn_dir.join("index.noun"),
        "  WordNet 3.0 Copyright\nentity n 1 1 ~ 1 1 00001000\ndog n 1 1 @ 1 1 00002000\n",
    )
    .unwrap();
    fs::write(wn_dir.join("noun.exc"), "dogs dog\n").unwrap();

    let finder = DataFinder::new(vec![base.clone()]);
    let wn: WordNetCorpusReader = corpus::wordnet_with_finder(&finder).unwrap();
    assert_eq!(wn.synset("dog.n.01").unwrap().definition(), "canine");

    let wnl_root = WordNetLemmatizer::load(&finder).unwrap();
    let wnl_stem = StemWordNetLemmatizer::new(wn.clone());
    assert_eq!(wnl_root.lemmatize("dogs", NOUN).unwrap(), "dog");
    assert_eq!(wnl_stem.lemmatize_default("dogs").unwrap(), "dog");

    // 2. WordNetIC + SentiWordNet.
    let ic_dir = base.join("corpora/wordnet_ic");
    fs::create_dir_all(&ic_dir).unwrap();
    fs::write(
        ic_dir.join("ic-demo.dat"),
        "wnver::demo\n1000n 20 ROOT\n2000n 5\n",
    )
    .unwrap();
    let wnic: WordNetICCorpusReader = corpus::wordnet_ic_with_finder(&finder).unwrap();
    let ic = wnic.ic("ic-demo.dat").unwrap();
    let dog = wn.synset("dog.n.01").unwrap();
    let entity = wn.synset("entity.n.01").unwrap();
    assert_eq!(dog.res_similarity(&entity, &ic).unwrap(), 0.0);

    let swn_dir = base.join("corpora/sentiwordnet");
    fs::create_dir_all(&swn_dir).unwrap();
    fs::write(
        swn_dir.join("SentiWordNet_3.0.0.txt"),
        "n\t00002000\t0.5\t0.0\tdog#1\tgood boy\n",
    )
    .unwrap();
    let swn: SentiWordNetCorpusReader = corpus::sentiwordnet_with_finder(&finder).unwrap();
    assert!((swn.senti_synset("dog.n.01").unwrap().unwrap().pos_score() - 0.5).abs() < 1e-12);

    // 3. PropBank, VerbNet, FrameNet, SemCor via facade readers + XXE safety check.
    let pb_dir = base.join("pb");
    fs::create_dir_all(pb_dir.join("frames")).unwrap();
    fs::write(
        pb_dir.join("prop.txt"),
        "wsj/00/wsj_0001.mrg 0 0 gold bark.01 vp--a 0:0-rel\n",
    )
    .unwrap();
    fs::write(
        pb_dir.join("frames/bark.xml"),
        "<!DOCTYPE frameset SYSTEM \"frameset.dtd\"><frameset><predicate lemma=\"bark\"><roleset id=\"bark.01\"><roles><role n=\"0\" descr=\"barker\"/></roles></roleset></predicate></frameset>",
    )
    .unwrap();
    let pb = PropBankCorpusReader::new(
        CorpusRoot::from_dir(&pb_dir).unwrap(),
        "prop.txt",
        FileIdSpec::pattern(r"frames/.*\.xml"),
        None,
    )
    .unwrap();
    assert_eq!(pb.roleset("bark.01").unwrap().id, "bark.01");

    let vn_dir = base.join("vn");
    fs::create_dir_all(&vn_dir).unwrap();
    fs::write(
        vn_dir.join("bark-38.xml"),
        r#"<!DOCTYPE VNCLASS SYSTEM "vn_class-3.dtd"><VNCLASS ID="bark-38"><MEMBERS><MEMBER name="bark" wn=""/></MEMBERS><THEMROLES/><FRAMES/><SUBCLASSES/></VNCLASS>"#,
    )
    .unwrap();
    let vn = VerbNetCorpusReader::new(
        CorpusRoot::from_dir(&vn_dir).unwrap(),
        FileIdSpec::pattern(r".*\.xml"),
    )
    .unwrap();
    assert_eq!(vn.longid("38").unwrap(), "bark-38");

    let fn_dir = base.join("fn");
    fs::create_dir_all(fn_dir.join("frame")).unwrap();
    fs::write(
        fn_dir.join("frameIndex.xml"),
        r#"<?xml version="1.0"?><frameIndex><frame ID="1" name="Noise"/></frameIndex>"#,
    )
    .unwrap();
    fs::write(
        fn_dir.join("frame/Noise.xml"),
        r#"<?xml version="1.0"?><frame ID="1" name="Noise"><definition>Sound.</definition></frame>"#,
    )
    .unwrap();
    let fn_r = FrameNetCorpusReader::new(CorpusRoot::from_dir(&fn_dir).unwrap()).unwrap();
    assert_eq!(fn_r.frame("Noise").unwrap().id, 1);

    let sc_dir = base.join("sc");
    fs::create_dir_all(&sc_dir).unwrap();
    fs::write(
        sc_dir.join("s.xml"),
        r#"<contextfile><context><p><s snum="1"><wf pos="NN">dog</wf></s></p></context></contextfile>"#,
    )
    .unwrap();
    let sc = SemcorCorpusReader::new(
        CorpusRoot::from_dir(&sc_dir).unwrap(),
        FileIdSpec::list(["s.xml"]),
    )
    .unwrap();
    assert_eq!(
        sc.tagged_chunks(None, SemcorTagMode::Pos).unwrap()[0].label(),
        "NN"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn facade_e2e_loads_real_corpus2_zip_packages_when_available() {
    use nltk_resf::corpus::wordnet::NOUN;
    use nltk_resf::stem::WordNetLemmatizer;

    let Some(finder) = live_nltk_data_finder() else {
        return;
    };

    if has_corpus(&finder, "corpora/wordnet") {
        let wn = corpus::wordnet_with_finder(&finder).unwrap();
        let dog = wn.synset("dog.n.01").unwrap();
        let cat = wn.synset("cat.n.01").unwrap();
        assert!((dog.path_similarity(&cat, true).unwrap().unwrap() - 0.2).abs() < 1e-6);

        let wnl = WordNetLemmatizer::load(&finder).unwrap();
        assert_eq!(wnl.lemmatize("dogs", NOUN).unwrap(), "dog");
        assert_eq!(wnl.lemmatize("us", NOUN).unwrap(), "u");
    }

    if has_corpus(&finder, "corpora/sentiwordnet") {
        let swn = corpus::sentiwordnet_with_finder(&finder).unwrap();
        assert!(
            (swn.senti_synset("breakdown.n.03")
                .unwrap()
                .unwrap()
                .neg_score()
                - 0.25)
                .abs()
                < 1e-12
        );
    }

    if has_corpus(&finder, "corpora/propbank") {
        let pb = corpus::propbank_with_finder(&finder).unwrap();
        assert_eq!(pb.roleset("turn.01").unwrap().roles.len(), 3);
    }

    if has_corpus(&finder, "corpora/verbnet") {
        let vn = corpus::verbnet_with_finder(&finder).unwrap();
        assert_eq!(vn.longid("37.10").unwrap(), "confess-37.10");
    }

    if has_corpus(&finder, "corpora/framenet_v17") {
        let fn17 = corpus::framenet_with_finder(&finder).unwrap();
        assert_eq!(fn17.frame_by_id(202).unwrap().name, "Arrest");
    }

    if has_corpus(&finder, "corpora/nombank.1.0") {
        let nb = corpus::nombank_with_finder(&finder).unwrap();
        assert_eq!(nb.roleset("perc-sign.01").unwrap().id, "perc-sign.01");
    }

    if has_corpus(&finder, "corpora/semcor") {
        let sc = corpus::semcor_with_finder(&finder).unwrap();
        assert_eq!(sc.fileids().len(), 352);
    }
}
