//! End-to-end integration tests for the `nltk::corpus` top-level facade (layer 3).

use std::fs;
use std::path::{Path, PathBuf};

use nltk::collections::{LazyMap, LazySequence, LazySubsequence};
use nltk::corpus;
use nltk::corpus::reader::{
    BracketParseCorpusReader, CategorizedCorpusReader, CorpusFilter, CorpusReader, CorpusRoot,
    DependencyCorpusReader, FileIdSpec, XMLCorpusReader,
};
use nltk::data::DataFinder;
use nltk::grammar::Nonterminal;
use nltk::{NltkError, SecurityErrorKind, induce_pcfg};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nltk_corpus_facade_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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
    let packages_root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../nltk-original/nltk_data/packages");
    if !packages_root.join("corpora/brown.zip").is_file() {
        return;
    }

    let finder = DataFinder::new(vec![packages_root]);

    let brown = corpus::brown_with_finder(&finder).unwrap();
    assert_eq!(brown.categories(Some(&["ca01"])).unwrap(), vec!["news"]);
    assert_eq!(
        brown.words(CorpusFilter::FileIds(&["ca01"])).unwrap()[0],
        "The"
    );

    let reuters = corpus::reuters_with_finder(&finder).unwrap();
    assert_eq!(
        reuters.categories(Some(&["training/9865"])).unwrap(),
        vec!["barley", "corn", "grain", "wheat"]
    );

    let shakespeare = corpus::shakespeare_with_finder(&finder).unwrap();
    let hamlet = shakespeare.xml(Some("hamlet.xml")).unwrap();
    assert_eq!(
        hamlet.find("TITLE").unwrap().text_content(),
        "The Tragedy of Hamlet, Prince of Denmark"
    );

    let knbc = corpus::knbc_with_finder(&finder).unwrap();
    let first = knbc.fileids()[0].clone();
    assert_eq!(knbc.sents(Some(&[first.as_str()])).unwrap()[0].len(), 9);
}
