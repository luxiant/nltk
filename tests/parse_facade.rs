//! Integration, golden parity, thread-safety, and security regression tests for the
//! top-level `nltk_resf` facade (`nltk_resf::chunk`, `nltk_resf::parse`, `nltk_resf::ccg`, `nltk_resf::tgrep`, and root symbols).

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::PathBuf;

use nltk_resf::chunk::named_entity::{
    BINARY_NE_RESOURCE_DIR, MULTICLASS_NE_RESOURCE_DIR, MaxentNeChunker, NEChunkParserTagger,
    WORDS_EN_BASIC_RESOURCE, ne_chunk_sents_with, ne_chunk_sents_with_finder, ne_chunk_with,
    ne_chunk_with_finder, shape, simplify_pos,
};
use nltk_resf::chunk::regexp::{
    ChunkString, RegexpChunkParser, RegexpChunkRule, tag_pattern2re_pattern,
};
use nltk_resf::chunk::util::{
    ChunkScore as UtilChunkScore, DEFAULT_CONLL_CHUNK_TYPES, IeerResult, accuracy, conllstr2tree,
    conlltags2tree, from_corpus_chunk_tree, ieerstr2tree, tagstr2tree, to_corpus_chunk_tree,
    tree2conllstr, tree2conlltags,
};
use nltk_resf::classify::{MaxentAlgorithm, MaxentTrainConfig};
use nltk_resf::data::DataFinder;
use nltk_resf::parse::chart::{
    BottomUpChartParser, BottomUpLeftCornerChartParser, Chart, ChartRuleKind, ChartStrategy, Edge,
    LeafEdge, LeftCornerChartParser, LeftCornerTable, SteppingChartParser, TopDownChartParser,
    TreeEdge,
};
use nltk_resf::parse::dependencygraph::DependencyGraph as SubmodDepGraph;
use nltk_resf::parse::earleychart::{
    IncrementalBottomUpChartParser, IncrementalBottomUpLeftCornerChartParser,
    IncrementalChartParser, IncrementalLeftCornerChartParser, IncrementalTopDownChartParser,
};
use nltk_resf::parse::pchart::{
    BeamSearchChartParser, InsideChartParser, LongestChartParser, RandomChartParser,
    UnsortedChartParser,
};
use nltk_resf::parse::recursivedescent::{RdStepOutcome, SteppingRecursiveDescentParser};
use nltk_resf::parse::shiftreduce::{SrStepOutcome, SteppingShiftReduceParser};
use nltk_resf::parse::util::{
    DEFAULT_TEST_COMMENT_CHARS, ExpectedParseResult, LoadedParser, extract_test_sentences,
    load_parser_with_finder, taggedsent_to_conll, taggedsents_to_conll,
};
use nltk_resf::parse::{
    DEFAULT_MAX_BEAM_SIZE, DEFAULT_MAX_CHUNK_LOOPS, DEFAULT_MAX_EDGES, DEFAULT_MAX_PARSE_DEPTH,
    DEFAULT_MAX_PARSE_TREE_NODES, DEFAULT_MAX_PARSES, DEFAULT_MAX_STEPS, DEFAULT_MAX_TOKENS,
    ParseLimits, ProbabilisticParserI,
};
use nltk_resf::pathsec::SafeRoot;
use nltk_resf::tag::TaggerI;
use nltk_resf::tree::TreeNode;
use nltk_resf::{
    CFG, ChartParser, ChunkParserI, ChunkScore, DependencyGraph, EarleyChartParser, NEChunkParser,
    NltkError, PCFG, ParserI, RecursiveDescentParser, RegexpParser, SecurityErrorKind,
    ShiftReduceParser, Tree, ViterbiParser, ne_chunk, ne_chunk_sents,
};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn parse_1_types_are_send_sync_and_preserve_dependencygraph_continuity() {
    // DD:DQ-128 — Verify all 12 root symbols and preserved DependencyGraph paths compile cleanly.
    assert_send_sync::<ParseLimits>();
    assert_send_sync::<ChunkScore>();
    assert_send_sync::<ChunkString>();
    assert_send_sync::<RegexpChunkRule>();
    assert_send_sync::<RegexpChunkParser>();
    assert_send_sync::<RegexpParser>();
    assert_send_sync::<NEChunkParserTagger>();
    assert_send_sync::<NEChunkParser>();
    assert_send_sync::<MaxentNeChunker>();
    assert_send_sync::<RecursiveDescentParser>();
    assert_send_sync::<SteppingRecursiveDescentParser>();
    assert_send_sync::<ShiftReduceParser>();
    assert_send_sync::<SteppingShiftReduceParser>();
    assert_send_sync::<TreeEdge>();
    assert_send_sync::<LeafEdge>();
    assert_send_sync::<Edge>();
    assert_send_sync::<LeftCornerTable>();
    assert_send_sync::<Chart>();
    assert_send_sync::<ChartRuleKind>();
    assert_send_sync::<ChartStrategy>();
    assert_send_sync::<ChartParser>();
    assert_send_sync::<TopDownChartParser>();
    assert_send_sync::<BottomUpChartParser>();
    assert_send_sync::<BottomUpLeftCornerChartParser>();
    assert_send_sync::<LeftCornerChartParser>();
    assert_send_sync::<SteppingChartParser>();
    assert_send_sync::<IncrementalChartParser>();
    assert_send_sync::<EarleyChartParser>();
    assert_send_sync::<IncrementalTopDownChartParser>();
    assert_send_sync::<IncrementalBottomUpChartParser>();
    assert_send_sync::<IncrementalBottomUpLeftCornerChartParser>();
    assert_send_sync::<IncrementalLeftCornerChartParser>();
    assert_send_sync::<ViterbiParser>();
    assert_send_sync::<InsideChartParser>();
    assert_send_sync::<RandomChartParser>();
    assert_send_sync::<UnsortedChartParser>();
    assert_send_sync::<LongestChartParser>();
    assert_send_sync::<BeamSearchChartParser>();
    assert_send_sync::<LoadedParser>();

    // Confirm ParseLimits confirmed defaults.
    assert_eq!(DEFAULT_MAX_TOKENS, 1_000);
    assert_eq!(DEFAULT_MAX_EDGES, 100_000);
    assert_eq!(DEFAULT_MAX_PARSES, 10_000);
    assert_eq!(DEFAULT_MAX_PARSE_DEPTH, 256);
    assert_eq!(DEFAULT_MAX_STEPS, 1_000_000);
    assert_eq!(DEFAULT_MAX_CHUNK_LOOPS, 64);
    assert_eq!(DEFAULT_MAX_BEAM_SIZE, 100_000);
    assert_eq!(DEFAULT_MAX_PARSE_TREE_NODES, 1_000_000);

    // Ensure existing `nltk_resf::DependencyGraph` and `nltk_resf::parse::dependencygraph::DependencyGraph`
    // remain untouched and identical types.
    let dg: DependencyGraph = SubmodDepGraph::new();
    assert!(dg.nodes().contains_key(&0));

    // Confirm top-level ne_chunk / ne_chunk_sents function pointers exist and typecheck.
    type NeChunkFn =
        fn(&[(String, String)], bool) -> nltk_resf::Result<nltk_resf::chunk::ChunkTree>;
    type NeChunkSentsFn =
        fn(&[&[(String, String)]], bool) -> nltk_resf::Result<Vec<nltk_resf::chunk::ChunkTree>>;
    let _fn_single: NeChunkFn = ne_chunk;
    let _fn_sents: NeChunkSentsFn = ne_chunk_sents;
    assert_eq!(
        BINARY_NE_RESOURCE_DIR,
        "chunkers/maxent_ne_chunker_tab/english_ace_binary/"
    );
    assert_eq!(
        MULTICLASS_NE_RESOURCE_DIR,
        "chunkers/maxent_ne_chunker_tab/english_ace_multiclass/"
    );
    assert_eq!(WORDS_EN_BASIC_RESOURCE, "en-basic");
}

#[test]
fn chunk_regexp_util_and_corpus_bridge_golden_parity() {
    let sent: Vec<(String, String)> = [
        ("the", "DT"),
        ("little", "JJ"),
        ("yellow", "JJ"),
        ("dog", "NN"),
        ("barked", "VBD"),
        ("at", "IN"),
        ("the", "DT"),
        ("cat", "NN"),
    ]
    .into_iter()
    .map(|(w, t)| (w.to_owned(), t.to_owned()))
    .collect();

    // Cascading grammar parity with NLTK book Chapter 7 / chunk.doctest.
    let grammar = r"
        NP: {<DT>?<JJ>*<NN>}
        PP: {<IN><NP>}
        VP: {<VBD><PP>}
    ";
    let cp = RegexpParser::new(grammar).unwrap();
    let tree = cp.parse(&sent).unwrap();
    assert_eq!(tree.label(), "S");
    assert_eq!(tree.children().len(), 2); // NP ("the little yellow dog") + VP ("barked at the cat")
    assert_eq!(tree.children()[0].as_node().unwrap().label(), "NP");
    assert_eq!(tree.children()[1].as_node().unwrap().label(), "VP");

    // Single-stage NP chunker evaluated with ChunkScore & chunk::util::accuracy.
    let np_cp = RegexpParser::new("NP: {<DT>?<JJ>*<NN>}").unwrap();
    let gold = tagstr2tree(
        "[ the/DT little/JJ yellow/JJ dog/NN ] barked/VBD at/IN [ the/DT cat/NN ]",
        "NP",
        "S",
        "/",
    )
    .unwrap();
    let score: UtilChunkScore = np_cp.evaluate(std::slice::from_ref(&gold)).unwrap();
    assert!((score.precision() - 1.0).abs() < 1e-12);
    assert!((score.recall() - 1.0).abs() < 1e-12);
    assert!((score.f1() - 1.0).abs() < 1e-12);
    assert!((accuracy(&np_cp, std::slice::from_ref(&gold)).unwrap() - 1.0).abs() < 1e-12);

    // Lossless conversion roundtrip with nltk_resf_corpus::reader::ChunkTree.
    let corpus_tree = to_corpus_chunk_tree(&gold);
    let back = from_corpus_chunk_tree(&corpus_tree, "NN");
    assert_eq!(back, gold);

    // CoNLL string & tags roundtrip + strict mode + chunk_types filtering.
    let tags = tree2conlltags(&gold).unwrap();
    let conll_str = tree2conllstr(&gold).unwrap();
    let from_str = conllstr2tree(&conll_str, Some(DEFAULT_CONLL_CHUNK_TYPES), "S").unwrap();
    assert_eq!(from_str, gold);
    let from_tags = conlltags2tree(&tags, Some(&["NP"]), "S", true).unwrap();
    assert_eq!(from_tags, gold);
    let stray = vec![("dog".to_owned(), "NN".to_owned(), "I-NP".to_owned())];
    assert!(conlltags2tree(&stray, None, "S", false).is_ok());
    assert!(matches!(
        conlltags2tree(&stray, None, "S", true),
        Err(NltkError::Domain {
            module: "chunk",
            ..
        })
    ));

    // IEER Document vs Tree static typing + CWE-407 linear scan guard.
    let doc_text = r#"<DOC>
<DOCNO> DOC-42 </DOCNO>
<DOCTYPE> NEWS </DOCTYPE>
<DATE_TIME> 2026-01-01 </DATE_TIME>
<BODY>
<HEADLINE> <b_enamex type="ORGANIZATION">Google<e_enamex> launches </HEADLINE>
<TEXT> <b_enamex type="PERSON">Ada Lovelace<e_enamex> wrote code </TEXT>
</BODY>
</DOC>"#;
    match ieerstr2tree(doc_text, "S").unwrap() {
        IeerResult::Document(doc) => {
            assert_eq!(doc.docno.as_deref(), Some("DOC-42"));
            assert!(doc.headline.is_some());
            assert_eq!(doc.text.children().len(), 3);
        }
        other => panic!("expected IeerResult::Document, got {other:?}"),
    }

    // ReDoS CWE-1333 adversarial tag pattern fails fast and cleanly.
    let evil = format!("{}{{", "x".repeat(5_000));
    assert!(tag_pattern2re_pattern(&evil).is_err());
}

#[test]
fn ne_chunk_memory_fixture_and_conditional_real_zip_model() {
    // 1. Offline deterministic in-memory train + ne_chunk_with + ne_chunk_sents_with + save_params.
    let make_sent = |name: &str, place: &str| {
        Tree::new(
            "S".to_owned(),
            vec![
                TreeNode::Node(Tree::new(
                    "PERSON".to_owned(),
                    vec![TreeNode::Leaf((name.to_owned(), "NNP".to_owned()))],
                )),
                TreeNode::Leaf(("visited".to_owned(), "VBD".to_owned())),
                TreeNode::Node(Tree::new(
                    "GPE".to_owned(),
                    vec![TreeNode::Leaf((place.to_owned(), "NNP".to_owned()))],
                )),
            ],
        )
    };
    let train_trees = vec![make_sent("Alice", "Paris"), make_sent("Bob", "London")];
    let cfg = MaxentTrainConfig::default()
        .with_algorithm(MaxentAlgorithm::Iis)
        .with_max_iter(10);
    let parser = NEChunkParser::train_with_config(&train_trees, &cfg, BTreeSet::new()).unwrap();

    let s1 = vec![
        ("Alice".to_owned(), "NNP".to_owned()),
        ("visited".to_owned(), "VBD".to_owned()),
        ("Paris".to_owned(), "NNP".to_owned()),
    ];
    let s2 = vec![
        ("Bob".to_owned(), "NNP".to_owned()),
        ("visited".to_owned(), "VBD".to_owned()),
        ("London".to_owned(), "NNP".to_owned()),
    ];
    assert_eq!(ne_chunk_with(&parser, &s1).unwrap(), train_trees[0]);
    let batch = ne_chunk_sents_with(&parser, &[&s1, &s2]).unwrap();
    assert_eq!(batch, train_trees);

    // TaggerI bridge via "word/POS" splitting.
    let bridged = parser
        .tagger()
        .tag(&["Alice/NNP", "visited/VBD", "Paris/NNP"])
        .unwrap();
    assert_eq!(bridged[0].1.as_deref(), Some("B-PERSON"));
    assert_eq!(bridged[1].1.as_deref(), Some("O"));
    assert_eq!(bridged[2].1.as_deref(), Some("B-GPE"));
    assert_eq!(shape("Alice"), "upcase");
    assert_eq!(simplify_pos("VBD"), "V");

    // Save to SafeRoot and reload via DataFinder.
    let tmp = std::env::temp_dir().join(format!("nltk_facade_ne_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let root = SafeRoot::new(&tmp).unwrap();
    let saved = parser
        .save_params(
            &root,
            "chunkers/maxent_ne_chunker_tab/english_ace_multiclass",
        )
        .unwrap();
    assert!(saved.as_path().join("mapping.tab").is_file());
    let local_finder = DataFinder::new(vec![tmp.clone()]);
    let reloaded = ne_chunk_with_finder(&local_finder, &s1, false).unwrap();
    assert_eq!(reloaded, train_trees[0]);
    let _ = fs::remove_dir_all(&tmp);

    // 2. Conditional live verification against real `maxent_ne_chunker_tab.zip` when available.
    // DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
    let live_finder = {
        let env_dirs: Vec<PathBuf> = std::env::var_os("NLTK_DATA")
            .map(|val| {
                std::env::split_paths(&val)
                    .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                    .collect()
            })
            .unwrap_or_default();
        if !env_dirs.is_empty() {
            Some(DataFinder::new(env_dirs))
        } else {
            let packages = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../nltk-original/nltk_data/packages");
            packages.is_dir().then(|| DataFinder::new(vec![packages]))
        }
    };
    if let Some(finder) = live_finder
        && finder
            .find("chunkers/maxent_ne_chunker_tab/english_ace_binary/weights.txt")
            .is_ok()
    {
        let sample: Vec<(String, String)> = [
            ("Mark", "NNP"),
            ("Pedersen", "NNP"),
            ("and", "CC"),
            ("John", "NNP"),
            ("Smith", "NNP"),
            ("are", "VBP"),
            ("working", "VBG"),
            ("at", "IN"),
            ("Google", "NNP"),
            (".", "."),
        ]
        .into_iter()
        .map(|(w, p)| (w.to_owned(), p.to_owned()))
        .collect();

        // Binary NE chunker (`NE`).
        let bin_tree = ne_chunk_with_finder(&finder, &sample, true).unwrap();
        let bin_chunks: Vec<&str> = bin_tree
            .children()
            .iter()
            .filter_map(|n| n.as_node().map(|t| t.label().as_str()))
            .collect();
        assert!(!bin_chunks.is_empty());
        assert!(bin_chunks.iter().all(|&lbl| lbl == "NE"));

        // Multiclass NE chunker (`PERSON`, `ORGANIZATION`, ...).
        let multi_trees = ne_chunk_sents_with_finder(&finder, &[&sample], false).unwrap();
        assert_eq!(multi_trees.len(), 1);
        let multi_labels: HashSet<&str> = multi_trees[0]
            .children()
            .iter()
            .filter_map(|n| n.as_node().map(|t| t.label().as_str()))
            .collect();
        assert!(multi_labels.contains("PERSON"));
        assert!(multi_labels.contains("ORGANIZATION"));
    }
}

#[test]
fn cfg_rd_sr_chart_earley_and_stepping_golden_parity() {
    let grammar = CFG::from_string(
        r#"
        S  -> NP VP
        PP -> "with" NP
        NP -> NP PP | Det Noun | "John" | "I"
        VP -> VP PP | Verb NP | Verb
        Det -> "the" | "my" | "a"
        Noun -> "dog" | "cookie"
        Verb -> "ate" | "saw"
        "#,
    )
    .unwrap();
    let sent = [
        "I", "saw", "John", "with", "a", "dog", "with", "my", "cookie",
    ];

    // All 9 chart + Earley + incremental parsers agree on the exact set of 5 golden parses.
    let to_set = |v: Vec<Tree<String, String>>| -> BTreeSet<Tree<String, String>> {
        v.into_iter().collect()
    };
    let expected = to_set(ChartParser::new(grammar.clone()).parse(&sent).unwrap());
    assert_eq!(expected.len(), 5);
    assert_eq!(
        to_set(
            TopDownChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            BottomUpChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            BottomUpLeftCornerChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            LeftCornerChartParser::new(grammar.clone())
                .unwrap()
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            SteppingChartParser::new(grammar.clone(), ChartStrategy::bottom_up())
                .unwrap()
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            EarleyChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            IncrementalTopDownChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            IncrementalBottomUpChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            IncrementalBottomUpLeftCornerChartParser::new(grammar.clone())
                .parse(&sent)
                .unwrap()
        ),
        expected
    );
    assert_eq!(
        to_set(
            IncrementalLeftCornerChartParser::new(grammar.clone())
                .unwrap()
                .parse(&sent)
                .unwrap()
        ),
        expected
    );

    // Non-left-recursive grammar for RD, SteppingRD, SR, SteppingSR.
    let acyclic = CFG::from_string(
        "
        S -> NP VP
        NP -> Det N | 'I'
        VP -> V NP
        Det -> 'the'
        N -> 'dog'
        V -> 'saw'
        ",
    )
    .unwrap();
    let short = ["I", "saw", "the", "dog"];
    let rd_trees = RecursiveDescentParser::new(acyclic.clone())
        .parse(&short)
        .unwrap();
    assert_eq!(rd_trees.len(), 1);

    let mut srd = SteppingRecursiveDescentParser::new(acyclic.clone());
    srd.initialize(&short).unwrap();
    assert!(matches!(srd.step().unwrap(), RdStepOutcome::Expanded(_)));
    assert_eq!(srd.parse(&short).unwrap(), rd_trees);

    let sr_trees = ShiftReduceParser::new(acyclic.clone())
        .parse(&short)
        .unwrap();
    assert_eq!(sr_trees, rd_trees);

    let mut ssr = SteppingShiftReduceParser::new(acyclic);
    ssr.initialize(&short).unwrap();
    assert!(matches!(ssr.step(), SrStepOutcome::Shifted(_)));
    assert_eq!(ssr.parse(&short).unwrap(), rd_trees);

    // Earley epsilon grammar parity.
    let eps = CFG::from_string("S -> A 'x'\nA ->").unwrap();
    assert_eq!(
        EarleyChartParser::new(eps.clone())
            .parse(&["x"])
            .unwrap()
            .len(),
        1
    );
    assert!(matches!(
        LeftCornerChartParser::new(eps),
        Err(NltkError::InvalidArgument { .. })
    ));
}

#[test]
fn probabilistic_viterbi_and_five_pchart_parsers_parity_and_determinism() {
    let pcfg = PCFG::from_string(
        "
        S -> NP VP [1.0]
        NP -> Det N [0.5] | NP PP [0.25] | 'John' [0.1] | 'I' [0.15]
        Det -> 'the' [0.8] | 'my' [0.2]
        N -> 'man' [0.5] | 'telescope' [0.5]
        VP -> VP PP [0.1] | V NP [0.7] | V [0.2]
        V -> 'ate' [0.35] | 'saw' [0.65]
        PP -> P NP [1.0]
        P -> 'with' [0.61] | 'under' [0.39]
        ",
    )
    .unwrap();
    let sent = ["I", "saw", "the", "man", "with", "my", "telescope"];

    let vit = ViterbiParser::new(pcfg.clone())
        .parse_one(&sent)
        .unwrap()
        .unwrap();
    let inside = InsideChartParser::new(pcfg.clone()).parse(&sent).unwrap();
    let rand1 = RandomChartParser::new(pcfg.clone(), 99)
        .parse(&sent)
        .unwrap();
    let rand2 = RandomChartParser::new(pcfg.clone(), 99)
        .parse(&sent)
        .unwrap();
    let unsorted = UnsortedChartParser::new(pcfg.clone()).parse(&sent).unwrap();
    let longest = LongestChartParser::new(pcfg.clone()).parse(&sent).unwrap();
    let beam = BeamSearchChartParser::new(pcfg.clone(), 64)
        .unwrap()
        .parse(&sent)
        .unwrap();

    assert_eq!(inside.len(), 2);
    assert_eq!(vit.tree(), inside[0].tree());
    assert!((vit.prob() - inside[0].prob()).abs() < 1e-12);
    assert_eq!(inside, rand1);
    assert_eq!(rand1, rand2);
    assert_eq!(inside, unsorted);
    assert_eq!(inside, longest);
    assert_eq!(inside, beam);

    // Beam bounds checked cleanly.
    assert!(matches!(
        BeamSearchChartParser::new(pcfg.clone(), 0),
        Err(NltkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        InsideChartParser::new(pcfg).with_beam_size(DEFAULT_MAX_BEAM_SIZE + 1),
        Err(NltkError::InvalidArgument { .. })
    ));
}

#[test]
fn parse_util_and_security_regressions() {
    // 1. CVE-2026-12886: Catalan tree blowup guarded by ParseLimits::max_parse_tree_nodes.
    let catalan = CFG::from_string("S -> S S | 'a'").unwrap();
    let limited = ChartParser::with_strategy(
        catalan,
        ChartStrategy::bottom_up_left_corner(),
        ParseLimits::default().with_max_parse_tree_nodes(128),
    )
    .unwrap();
    assert!(matches!(
        limited.parse(&["a"; 10]),
        Err(NltkError::Domain {
            module: "parse",
            ..
        })
    ));

    // 2. CWE-116: DOT injection escaping and NUL rejection.
    let mut chart = Chart::new(&["say \"hi\"\nnow"]);
    chart
        .insert(Edge::Leaf(LeafEdge::new("say \"hi\"\nnow", 0)), vec![])
        .unwrap();
    let dot = chart.dot_digraph().unwrap();
    assert!(dot.contains(r#"say \"hi\"\nnow"#));
    assert!(Chart::new(&["nul\0tok"]).dot_digraph().is_err());

    // 3. CWE-93: CoNLL field injection rejection and valid output parity.
    let good = vec![("This".to_owned(), "DT".to_owned())];
    assert_eq!(
        taggedsent_to_conll(&good).unwrap(),
        vec!["1\tThis\t_\tDT\tDT\t_\t0\ta\t_\t_\n"]
    );
    assert_eq!(taggedsents_to_conll(&[&good]).unwrap().len(), 2);
    let bad = vec![("evil\tcol".to_owned(), "NN".to_owned())];
    assert!(matches!(
        taggedsent_to_conll(&bad),
        Err(NltkError::InvalidArgument { .. })
    ));

    // 4. extract_test_sentences + load_parser_with_finder (.cfg, .pcfg, reject .pickle).
    let suite = "# header\nTrue: I run\n2: I saw a dog\n";
    let extracted = extract_test_sentences(suite, DEFAULT_TEST_COMMENT_CHARS).unwrap();
    assert_eq!(extracted.len(), 2);
    assert_eq!(extracted[0].1, Some(ExpectedParseResult::Grammatical(true)));
    assert_eq!(extracted[1].1, Some(ExpectedParseResult::Count(2)));

    let tmp = std::env::temp_dir().join(format!("nltk_facade_load_parser_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("grammars")).unwrap();
    fs::write(tmp.join("grammars/mini.cfg"), "S -> 'a' 'b'\n").unwrap();
    fs::write(tmp.join("grammars/mini.pcfg"), "S -> 'a' 'b' [1.0]\n").unwrap();

    let finder = DataFinder::new(vec![tmp.clone()]);
    assert!(matches!(
        load_parser_with_finder(&finder, "grammars/mini.cfg").unwrap(),
        LoadedParser::Cfg(_)
    ));
    assert!(matches!(
        load_parser_with_finder(&finder, "grammars/mini.pcfg").unwrap(),
        LoadedParser::Pcfg(_)
    ));
    assert!(matches!(
        load_parser_with_finder(&finder, "grammars/evil.pickle"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::UnsafeDeserialization,
            ..
        })
    ));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn parse_2_facade_root_exports_and_featurechart_sem_golden_parity() {
    // Verify all 8 new parse-2 root convenience symbols are accessible without wildcards.
    use nltk_resf::featstruct::{FeatKey, FeatValue};
    use nltk_resf::parse::featurechart::{
        FeatureBottomUpChartParser, FeatureBottomUpLeftCornerChartParser,
        FeatureIncrementalBottomUpChartParser, FeatureIncrementalBottomUpLeftCornerChartParser,
        FeatureIncrementalChartParser, FeatureIncrementalTopDownChartParser,
        FeatureLeftCornerChartParser, FeatureTopDownChartParser, feature_tree_to_string_tree,
    };
    use nltk_resf::sem::logic::Expression;
    use nltk_resf::{
        CCGChartParser, CCGLexicon, FeatureChartParser, FeatureEarleyChartParser, FeatureParserI,
        NonprojectiveDependencyParser, ProjectiveDependencyParser, TransitionParser,
    };

    // Preserve existing DependencyGraph facade paths alongside parse-2 extensions.
    let _dg_root: nltk_resf::DependencyGraph =
        nltk_resf::parse::dependencygraph::DependencyGraph::new();
    let _dg_mod: nltk_resf::parse::DependencyGraph = _dg_root;

    let sem_grammar = nltk_resf::FeatureGrammar::from_string(
        r#"
        % start S
        S[SEM=<?vp(?subj)>] -> NP[NUM=?n, SEM=?subj] VP[NUM=?n, SEM=?vp]
        VP[NUM=?n, SEM=?v] -> IV[NUM=?n, SEM=?v]
        NP[NUM=sg, SEM=<cyril>] -> 'Cyril'
        IV[NUM=sg, SEM=<\x.bark(x)>] -> 'barks'
        IV[NUM=pl, SEM=<\x.bark(x)>] -> 'bark'
        "#,
    )
    .unwrap();

    let parsers: Vec<Box<dyn FeatureParserI>> = vec![
        Box::new(FeatureChartParser::new(sem_grammar.clone())),
        Box::new(FeatureTopDownChartParser::new(sem_grammar.clone())),
        Box::new(FeatureBottomUpChartParser::new(sem_grammar.clone())),
        Box::new(FeatureBottomUpLeftCornerChartParser::new(
            sem_grammar.clone(),
        )),
        Box::new(FeatureLeftCornerChartParser::new(sem_grammar.clone()).unwrap()),
        Box::new(FeatureEarleyChartParser::new(sem_grammar.clone())),
        Box::new(FeatureIncrementalChartParser::new(sem_grammar.clone())),
        Box::new(FeatureIncrementalTopDownChartParser::new(
            sem_grammar.clone(),
        )),
        Box::new(FeatureIncrementalBottomUpChartParser::new(
            sem_grammar.clone(),
        )),
        Box::new(FeatureIncrementalBottomUpLeftCornerChartParser::new(
            sem_grammar.clone(),
        )),
    ];

    let expected_sem = Expression::from_string("bark(cyril)").unwrap();
    for parser in &parsers {
        let trees = parser.parse(&["Cyril", "barks"]).unwrap();
        assert_eq!(trees.len(), 1);
        assert_eq!(
            trees[0].label().get(&FeatKey::name("SEM")),
            Some(&FeatValue::Expression(expected_sem.clone()))
        );
        let str_tree = feature_tree_to_string_tree(&trees[0]);
        assert!(str_tree.label().starts_with("S["));
        // Number disagreement fails cleanly with 0 parses.
        assert!(parser.parse(&["Cyril", "bark"]).unwrap().is_empty());
    }

    // Touch remaining root convenience imports to verify public type identity.
    let dep_g = nltk_resf::DependencyGrammar::from_string("'runs' -> 'dog'").unwrap();
    assert_eq!(
        ProjectiveDependencyParser::new(dep_g.clone())
            .parse(&["dog", "runs"])
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        NonprojectiveDependencyParser::new(dep_g)
            .parse(&["dog", "runs"])
            .unwrap()
            .len(),
        1
    );
    let _tp = TransitionParser::new(nltk_resf::parse::TransitionMode::ArcStandard);
    let lex = CCGLexicon::from_string(":- S\na => S\n", false).unwrap();
    assert_eq!(
        CCGChartParser::new(lex, nltk_resf::ccg::DefaultRuleSet)
            .parse(&["a"])
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn live_fcfg_grammars_conditional_golden_parity() {
    use nltk_resf::featstruct::{FeatKey, FeatValue};
    use nltk_resf::sem::logic::Expression;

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
            let packages = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../nltk-original/nltk_data/packages");
            if !packages.is_dir() {
                return;
            }
            DataFinder::new(vec![packages])
        }
    };

    // 1. book_grammars/feat0.fcfg
    if finder.find("grammars/book_grammars/feat0.fcfg").is_ok() {
        let loaded = load_parser_with_finder(&finder, "grammars/book_grammars/feat0.fcfg").unwrap();
        assert!(matches!(loaded, LoadedParser::Fcfg(_)));
        assert_eq!(
            loaded.parse(&["Kim", "likes", "children"]).unwrap().len(),
            1
        );
        assert!(
            loaded
                .parse(&["Kim", "like", "children"])
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            loaded
                .parse_features(&["Kim", "likes", "children"])
                .unwrap()
                .len(),
            1
        );
    }

    // 2. book_grammars/feat1.fcfg (slash feature + empty gap production)
    if finder.find("grammars/book_grammars/feat1.fcfg").is_ok() {
        let loaded = load_parser_with_finder(&finder, "grammars/book_grammars/feat1.fcfg").unwrap();
        assert_eq!(
            loaded
                .parse(&["who", "do", "you", "claim", "that", "you", "like"])
                .unwrap()
                .len(),
            1
        );
    }

    // 3. sample_grammars/sem0.fcfg (lambda SEM beta reduction)
    if finder.find("grammars/sample_grammars/sem0.fcfg").is_ok() {
        let loaded =
            load_parser_with_finder(&finder, "grammars/sample_grammars/sem0.fcfg").unwrap();
        let trees = loaded.parse_features(&["Cyril", "barks"]).unwrap();
        assert_eq!(trees.len(), 1);
        assert_eq!(
            trees[0].label().get(&FeatKey::name("SEM")),
            Some(&FeatValue::Expression(
                Expression::from_string("bark(cyril)").unwrap()
            ))
        );
    }

    // 4. book_grammars/simple-sem.fcfg (quantifiers & transitive verbs)
    if finder
        .find("grammars/book_grammars/simple-sem.fcfg")
        .is_ok()
    {
        let loaded =
            load_parser_with_finder(&finder, "grammars/book_grammars/simple-sem.fcfg").unwrap();
        let trees = loaded.parse_features(&["every", "dog", "barks"]).unwrap();
        assert_eq!(trees.len(), 1);
        assert_eq!(
            trees[0].label().get(&FeatKey::name("SEM")),
            Some(&FeatValue::Expression(
                Expression::from_string("all x.(dog(x) -> bark(x))").unwrap()
            ))
        );
    }
}

#[test]
fn dependency_parsers_projective_nonprojective_and_transition_e2e() {
    use nltk_resf::parse::nonprojectivedependencyparser::{
        DependencyScorerI, NaiveBayesDependencyScorer, NonprojectiveDependencyParser,
        ProbabilisticNonprojectiveDependencyParser, ProbabilisticNonprojectiveParser,
    };
    use nltk_resf::parse::projectivedependencyparser::{
        DEFAULT_PROJECTIVE_MAX_TOKENS, ProbabilisticProjectiveDependencyParser,
        ProjectiveDependencyParser,
    };
    use nltk_resf::parse::transitionparser::{
        Configuration, TransitionMode, TransitionOp, TransitionParser, TransitionScorer,
    };

    // 1. Projective rule-based & probabilistic parsers.
    let dg = nltk_resf::DependencyGrammar::from_string(
        "'fell' -> 'price' | 'stock'\n'price' -> 'of' 'the'\n'of' -> 'stock'\n'stock' -> 'the'\n",
    )
    .unwrap();
    let pdp = ProjectiveDependencyParser::new(dg);
    assert_eq!(
        pdp.parse(&["the", "price", "of", "the", "stock", "fell"])
            .unwrap()
            .len(),
        3
    );
    let over: Vec<&str> = vec!["the"; DEFAULT_PROJECTIVE_MAX_TOKENS + 1];
    assert!(matches!(
        pdp.parse(&over),
        Err(NltkError::InvalidArgument { .. })
    ));

    let conll = "\
Cathy\tN\t2\tSUBJ
zag\tV\t0\tROOT
hen\tPron\t2\tOBJ
wild\tAdj\t5\tMOD
zwaaien\tV\t2\tVC
.\tPunc\t5\tPUNC
";
    let train_graph = nltk_resf::DependencyGraph::from_conll(conll).unwrap();
    let mut ppdp = ProbabilisticProjectiveDependencyParser::new();
    ppdp.train(std::slice::from_ref(&train_graph)).unwrap();
    let scored = ppdp
        .parse_with_scores(&["Cathy", "zag", "hen", "wild", "zwaaien", "."])
        .unwrap();
    assert_eq!(scored[0].0.to_string(), "(zag Cathy hen (zwaaien wild .))");

    // 2. Non-projective rule-based & Chu-Liu/Edmonds + NaiveBayesDependencyScorer.
    let ndp_g = nltk_resf::DependencyGrammar::from_string(
        "'taught' -> 'play' | 'man'\n'man' -> 'the'\n'play' -> 'golf' | 'dog' | 'to'\n'dog' -> 'his'\n",
    )
    .unwrap();
    let ndp = NonprojectiveDependencyParser::new(ndp_g);
    let np_graphs = ndp
        .parse(&["the", "man", "taught", "his", "dog", "to", "play", "golf"])
        .unwrap();
    assert_eq!(np_graphs.len(), 1);
    assert_eq!(
        np_graphs[0].to_tree().unwrap().to_string(),
        "(taught (man the) (play (dog his) to golf))"
    );

    let scorer = NaiveBayesDependencyScorer::train(std::slice::from_ref(&train_graph)).unwrap();
    assert!(scorer.score(&train_graph).unwrap().len() == train_graph.len());
    let mut npp: ProbabilisticNonprojectiveParser =
        ProbabilisticNonprojectiveDependencyParser::new();
    npp.train(&[train_graph]).unwrap();
    let mst = npp
        .parse(
            &["Cathy", "zag", "hen", "zwaaien", "."],
            &[Some("N"), Some("V"), Some("Pron"), Some("V"), Some("Punc")],
        )
        .unwrap();
    assert_eq!(mst.len(), 1);
    assert!(mst[0].contains_cycle().is_none());

    // 3. TransitionParser: ArcStandard/ArcEager + custom TransitionScorer + non-pickle persistence.
    let ud = nltk_resf::DependencyGraph::from_conll(
        "his\tPRP$\t2\tnmod:poss\ndog\tNN\t3\tnsubj\nbarks\tVBZ\t0\tROOT\n",
    )
    .unwrap();
    let conf = Configuration::new(&ud).unwrap();
    assert!(
        conf.extract_features()
            .iter()
            .any(|f| f == "BUF_0_FORM_his")
    );

    let mut tp = TransitionParser::new(TransitionMode::ArcStandard);
    assert_eq!(tp.train(std::slice::from_ref(&ud), 12, 7).unwrap(), 1);
    let out = tp.parse(std::slice::from_ref(&ud)).unwrap();
    assert_eq!(
        out[0].get_by_address(1).unwrap().rel.as_deref(),
        Some("nmod:poss")
    );

    // Custom TransitionScorer injection.
    struct AlwaysShift;
    impl TransitionScorer for AlwaysShift {
        fn score_transitions(
            &self,
            _features: &[String],
        ) -> nltk_resf::Result<Vec<(TransitionOp, f64)>> {
            Ok(vec![(TransitionOp::Shift, 1.0)])
        }
    }
    let custom_tp = TransitionParser::with_scorer(
        TransitionMode::ArcEager,
        Box::new(AlwaysShift),
        ParseLimits::default(),
    )
    .unwrap();
    assert_eq!(custom_tp.parse(&[ud]).unwrap().len(), 1);
}

#[test]
fn ccg_facade_derivation_semantics_and_security_e2e() {
    use nltk_resf::ccg::{
        CCGChartParser, CCGLexicon, DefaultRuleSet, ccg_tree_to_string_tree, format_ccg_derivation,
    };
    use nltk_resf::sem::logic::Expression;

    let lex = CCGLexicon::from_string(
        r#"
        :- S, NP, N
        She => NP {she}
        has => (S\NP)/NP {\x y.have(y, x)}
        a => NP/N {\P.exists z.P(z)}
        book => N {book}
        "#,
        true,
    )
    .unwrap();
    let parser = CCGChartParser::new(lex, DefaultRuleSet);
    let parses = parser.parse(&["She", "has", "a", "book"]).unwrap();
    assert_eq!(parses.len(), 7);
    let expected = Expression::from_string("have(she,exists x.book(x))").unwrap();
    for p in &parses {
        assert_eq!(p.label().token.semantics(), Some(&expected));
    }
    let deriv = format_ccg_derivation(&parses[0]);
    assert!(deriv.contains("have(she,exists x.book(x))"));
    assert!(ccg_tree_to_string_tree(&parses[0]).label().contains("S"));

    // CWE-1333 linear-time rejection on crafted `=` run.
    let crafted = format!("tok{}", "=".repeat(150_000));
    assert!(CCGLexicon::from_string(&crafted, false).is_err());
}

#[test]
fn tgrep_facade_operators_macros_labels_and_security_e2e() {
    use nltk_resf::tgrep::{
        TgrepMatch, tgrep_compile, tgrep_nodes, tgrep_positions, tgrep_tokenize,
    };
    use nltk_resf::tree::TreePosition;

    let tree = Tree::from_string(
        "(S (NP-SBJ (DT the) (JJ big) (NN dog)) (VP (VBD bit) (NP-OBJ (DT a) (NN cat))))",
    )
    .unwrap();
    assert_eq!(
        tgrep_tokenize("NP-SBJ < DT $.. VP").unwrap(),
        vec!["NP-SBJ", "<", "DT", "$..", "VP"]
    );

    let compiled =
        tgrep_compile("@ SBJ /SBJ/;\n@ OBJ /OBJ/;\nS < @SBJ=s < (VP=v < @OBJ) : =s .. =v").unwrap();
    let trees = [tree];
    let pos = tgrep_positions(&compiled, &trees, true).unwrap();
    assert_eq!(pos, vec![vec![TreePosition::root()]]);

    let matches = tgrep_nodes("DT $ JJ", &trees, true).unwrap();
    assert_eq!(matches[0].len(), 1);
    assert!(matches!(matches[0][0], TgrepMatch::Subtree(sub) if sub.label() == "DT"));

    // CWE-674 nesting depth guard & BoundedRegex complexity SecurityViolation.
    assert!(matches!(
        tgrep_compile(&format!("{}NN{}", "(".repeat(55), ")".repeat(55))),
        Err(NltkError::Domain {
            module: "tgrep",
            ..
        })
    ));
    assert!(matches!(
        tgrep_compile("/(a{1000}){1000}/"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::RegexComplexityExceeded,
            ..
        })
    ));
}
