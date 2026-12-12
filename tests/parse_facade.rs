//! Integration, golden parity, thread-safety, and security regression tests for the
//! `parse-1` top-level `nltk` facade (`nltk::chunk`, `nltk::parse`, and 12 root symbols).

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::PathBuf;

use nltk::chunk::named_entity::{
    BINARY_NE_RESOURCE_DIR, MULTICLASS_NE_RESOURCE_DIR, MaxentNeChunker, NEChunkParserTagger,
    WORDS_EN_BASIC_RESOURCE, ne_chunk_sents_with, ne_chunk_sents_with_finder, ne_chunk_with,
    ne_chunk_with_finder, shape, simplify_pos,
};
use nltk::chunk::regexp::{
    ChunkString, RegexpChunkParser, RegexpChunkRule, tag_pattern2re_pattern,
};
use nltk::chunk::util::{
    ChunkScore as UtilChunkScore, DEFAULT_CONLL_CHUNK_TYPES, IeerResult, accuracy, conllstr2tree,
    conlltags2tree, from_corpus_chunk_tree, ieerstr2tree, tagstr2tree, to_corpus_chunk_tree,
    tree2conllstr, tree2conlltags,
};
use nltk::classify::{MaxentAlgorithm, MaxentTrainConfig};
use nltk::data::DataFinder;
use nltk::parse::chart::{
    BottomUpChartParser, BottomUpLeftCornerChartParser, Chart, ChartRuleKind, ChartStrategy, Edge,
    LeafEdge, LeftCornerChartParser, LeftCornerTable, SteppingChartParser, TopDownChartParser,
    TreeEdge,
};
use nltk::parse::dependencygraph::DependencyGraph as SubmodDepGraph;
use nltk::parse::earleychart::{
    IncrementalBottomUpChartParser, IncrementalBottomUpLeftCornerChartParser,
    IncrementalChartParser, IncrementalLeftCornerChartParser, IncrementalTopDownChartParser,
};
use nltk::parse::pchart::{
    BeamSearchChartParser, InsideChartParser, LongestChartParser, RandomChartParser,
    UnsortedChartParser,
};
use nltk::parse::recursivedescent::{RdStepOutcome, SteppingRecursiveDescentParser};
use nltk::parse::shiftreduce::{SrStepOutcome, SteppingShiftReduceParser};
use nltk::parse::util::{
    DEFAULT_TEST_COMMENT_CHARS, ExpectedParseResult, LoadedParser, extract_test_sentences,
    load_parser_with_finder, taggedsent_to_conll, taggedsents_to_conll,
};
use nltk::parse::{
    DEFAULT_MAX_BEAM_SIZE, DEFAULT_MAX_CHUNK_LOOPS, DEFAULT_MAX_EDGES, DEFAULT_MAX_PARSE_DEPTH,
    DEFAULT_MAX_PARSE_TREE_NODES, DEFAULT_MAX_PARSES, DEFAULT_MAX_STEPS, DEFAULT_MAX_TOKENS,
    ParseLimits, ProbabilisticParserI,
};
use nltk::pathsec::SafeRoot;
use nltk::tag::TaggerI;
use nltk::tree::TreeNode;
use nltk::{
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

    // Ensure existing `nltk::DependencyGraph` and `nltk::parse::dependencygraph::DependencyGraph`
    // remain untouched and identical types.
    let dg: DependencyGraph = SubmodDepGraph::new();
    assert!(dg.nodes().contains_key(&0));

    // Confirm top-level ne_chunk / ne_chunk_sents function pointers exist and typecheck.
    type NeChunkFn = fn(&[(String, String)], bool) -> nltk::Result<nltk::chunk::ChunkTree>;
    type NeChunkSentsFn =
        fn(&[&[(String, String)]], bool) -> nltk::Result<Vec<nltk::chunk::ChunkTree>>;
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

    // Lossless conversion roundtrip with nltk_corpus::reader::ChunkTree.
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
    let packages =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nltk-original/nltk_data/packages");
    if packages.is_dir() {
        let finder = DataFinder::new(vec![packages]);
        if finder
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
