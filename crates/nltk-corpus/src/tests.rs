#[cfg(test)]
mod suite {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    use nltk_resf_core::tree::{Tree, TreeNode};
    use nltk_resf_infra::collections::{LazyMap, LazySequence, LazySubsequence};
    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
    use nltk_resf_infra::{NltkError, SecurityErrorKind};
    use nltk_resf_text::tokenize::LineTokenizer;

    use crate::encoding::{CorpusEncoding, EncodingSpec};
    use crate::limits::CorpusLimits;
    use crate::loaders;
    use crate::reader::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nltk_corpus_unit_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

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

    fn has_corpus(finder: &DataFinder, resource: &str) -> bool {
        finder.find(resource).is_ok() || finder.find(&format!("{resource}/")).is_ok()
    }

    #[test]
    fn all_corpus_readers_and_views_are_send_and_sync() {
        assert_send_sync::<CorpusRoot>();
        assert_send_sync::<CorpusEncoding>();
        assert_send_sync::<EncodingSpec>();
        assert_send_sync::<CorpusLimits>();
        assert_send_sync::<CorpusBase>();
        assert_send_sync::<CategoryMap>();
        assert_send_sync::<CorpusView<String>>();
        assert_send_sync::<PlaintextCorpusReader>();
        assert_send_sync::<CategorizedPlaintextCorpusReader>();
        assert_send_sync::<WordListCorpusReader>();
        assert_send_sync::<StopwordsCorpusReader>();
        assert_send_sync::<SwadeshCorpusReader>();
        assert_send_sync::<CMUDictCorpusReader>();
        assert_send_sync::<TaggedCorpusReader>();
        assert_send_sync::<CategorizedTaggedCorpusReader>();
        assert_send_sync::<ChunkedCorpusReader>();
        assert_send_sync::<ConllCorpusReader>();
        assert_send_sync::<ConllChunkCorpusReader>();
        assert_send_sync::<BracketParseCorpusReader>();
        assert_send_sync::<CategorizedBracketParseCorpusReader>();
        assert_send_sync::<DependencyCorpusReader>();
        assert_send_sync::<KNBCorpusReader>();
        assert_send_sync::<XMLCorpusReader>();
        assert_send_sync::<OpinionLexiconCorpusReader>();
        assert_send_sync::<CategorizedSentencesCorpusReader>();
        assert_send_sync::<StringCategoryCorpusReader>();
        assert_send_sync::<TwitterCorpusReader>();
    }

    #[test]
    fn pure_rust_encodings_decode_all_nine_variants_and_reject_invalid_bytes() {
        assert_eq!(
            CorpusEncoding::Utf8.decode_bytes(b"hello").unwrap(),
            "hello"
        );
        assert!(matches!(
            CorpusEncoding::Utf8.decode_bytes(&[0xFF, 0xFE]),
            Err(NltkError::Serialization { .. })
        ));

        assert_eq!(CorpusEncoding::Ascii.decode_bytes(b"abc").unwrap(), "abc");
        assert!(matches!(
            CorpusEncoding::Ascii.decode_bytes(&[0x80]),
            Err(NltkError::Serialization { .. })
        ));

        assert_eq!(
            CorpusEncoding::Latin1.decode_bytes(&[0xE9, 0xFC]).unwrap(),
            "\u{00E9}\u{00FC}"
        );
        assert_eq!(
            CorpusEncoding::Windows1252
                .decode_bytes(&[0x80, 0x92])
                .unwrap(),
            "\u{20AC}\u{2019}"
        );
        assert!(matches!(
            CorpusEncoding::Windows1252.decode_bytes(&[0x81]),
            Err(NltkError::Serialization { .. })
        ));

        // ISO-8859-2: 0xA1 -> U+0104 (Ą), 0xFC -> U+00FC (ü).
        assert_eq!(
            CorpusEncoding::Iso8859_2
                .decode_bytes(&[0xA1, 0xFC])
                .unwrap(),
            "\u{0104}\u{00FC}"
        );
        // ISO-8859-15: 0xA4 -> U+20AC (€), 0xBD -> U+0153 (œ).
        assert_eq!(
            CorpusEncoding::Iso8859_15
                .decode_bytes(&[0xA4, 0xBD])
                .unwrap(),
            "\u{20AC}\u{0153}"
        );

        // UTF-16 LE & BE with BOM.
        assert_eq!(
            CorpusEncoding::Utf16Le
                .decode_bytes(&[0xFF, 0xFE, 0x41, 0x00, 0x42, 0x00])
                .unwrap(),
            "AB"
        );
        assert_eq!(
            CorpusEncoding::Utf16Be
                .decode_bytes(&[0xFE, 0xFF, 0x00, 0x41, 0x00, 0x42])
                .unwrap(),
            "AB"
        );
        assert!(matches!(
            CorpusEncoding::Utf16Le.decode_bytes(&[0x41]),
            Err(NltkError::Serialization { .. })
        ));

        // EUC-JP: "携帯" (0xB7 0xC8 0xC2 0xD3) + SS2 half-width katakana "ｱ" (0x8E 0xB1).
        assert_eq!(
            CorpusEncoding::EucJp
                .decode_bytes(&[0xB7, 0xC8, 0xC2, 0xD3, 0x8E, 0xB1])
                .unwrap(),
            "携帯ｱ"
        );
        assert!(matches!(
            CorpusEncoding::EucJp.decode_bytes(&[0xB7]),
            Err(NltkError::Serialization { .. })
        ));
        assert!(matches!(
            CorpusEncoding::EucJp.decode_bytes(&[0x8F, 0xA1, 0xA1]),
            Err(NltkError::Serialization { .. })
        ));

        // EncodingSpec pattern matching.
        let spec = EncodingSpec::from_patterns(
            &[
                ("science", CorpusEncoding::Latin1),
                ("rural", CorpusEncoding::Utf8),
            ],
            CorpusEncoding::Ascii,
            &RedosLimits::default(),
        )
        .unwrap();
        assert_eq!(spec.resolve("science.txt"), CorpusEncoding::Latin1);
        assert_eq!(spec.resolve("rural.txt"), CorpusEncoding::Utf8);
        assert_eq!(spec.resolve("other.txt"), CorpusEncoding::Ascii);
    }

    #[test]
    fn block_readers_block_iter_and_corpus_view_compose_with_lazy_sequence() {
        let text = "line one\nline two\n\npara two line one\n";
        let mut cur = Cursor::new(text.as_bytes());
        assert_eq!(
            read_blankline_block(&mut cur).unwrap(),
            vec!["line one\nline two\n"]
        );
        assert_eq!(
            read_blankline_block(&mut cur).unwrap(),
            vec!["para two line one\n"]
        );
        assert!(read_blankline_block(&mut cur).unwrap().is_empty());

        let iter = CorpusBlockIter::new(Cursor::new(b"a b\nc d\n"), read_whitespace_block);
        let collected: Vec<String> = iter.collect::<nltk_resf_infra::Result<Vec<_>>>().unwrap();
        assert_eq!(collected, vec!["a", "b", "c", "d"]);

        let sexprs =
            read_sexpr_block("; comment\n(S (NP dog))\n(S (VP ran))\n", Some(';')).unwrap();
        assert_eq!(sexprs, vec!["(S (NP dog))", "(S (VP ran))"]);

        let rx = BoundedRegex::new(r"^===", RedosLimits::default()).unwrap();
        let blocks = read_regexp_block("=== A\nbody1\n=== B\nbody2\n", &rx, None).unwrap();
        assert_eq!(blocks, vec!["=== A\nbody1\n", "=== B\nbody2\n"]);

        // CorpusView implements LazySequence and composes with LazySubsequence + LazyMap.
        let view = CorpusView::from_vec(vec![
            "alpha".to_owned(),
            "beta".to_owned(),
            "gamma".to_owned(),
        ]);
        let sub = LazySubsequence::new(view, 1, 3);
        let mapped = LazyMap::new(sub, |s: String| s.to_uppercase());
        assert_eq!(mapped.len(), 2);
        assert_eq!(mapped.iter().collect::<Vec<_>>(), vec!["BETA", "GAMMA"]);
        assert_eq!(mapped.iter().collect::<Vec<_>>(), vec!["BETA", "GAMMA"]);
    }

    #[test]
    fn plaintext_wordlist_stopwords_swadesh_and_cmudict_match_golden_parity() {
        let base = temp_dir("text_lex");
        // Plaintext fixture matching corpus.doctest regression test.
        let pt_dir = base.join("pt");
        fs::create_dir_all(&pt_dir).unwrap();
        fs::write(
            pt_dir.join("a.txt"),
            "This is the first sentence.  Here is another\nsentence!  And here's a third sentence.\n\nThis is the second paragraph.  Tokenization is currently\nfairly simple, so the period in Mr. gets tokenized.\n",
        )
        .unwrap();
        fs::write(pt_dir.join("b.txt"), "This is the second file.").unwrap();

        let pt = PlaintextCorpusReader::new(
            CorpusRoot::from_dir(&pt_dir).unwrap(),
            FileIdSpec::pattern(r".*\.txt"),
        )
        .unwrap();
        assert_eq!(pt.fileids(), &["a.txt", "b.txt"]);
        assert_eq!(pt.words(None).unwrap().len(), 46);
        assert_eq!(pt.words(Some(&["a.txt"])).unwrap().len(), 40);
        assert_eq!(
            pt.words(Some(&["b.txt"])).unwrap(),
            vec!["This", "is", "the", "second", "file", "."]
        );
        // Offline injected sent_tokenizer works without punkt_tab.
        let sents = pt
            .sents_with(&LineTokenizer::new(), Some(&["b.txt"]))
            .unwrap();
        assert_eq!(
            sents,
            vec![vec!["This", "is", "the", "second", "file", "."]]
        );
        // Missing punkt_tab on isolated finder returns explicit Lookup error.
        let empty_finder = DataFinder::new(vec![base.join("nonexistent_data")]);
        assert!(matches!(
            pt.sents_with_finder(&empty_finder, None),
            Err(NltkError::Lookup { .. })
        ));

        // StopwordsCorpusReader virtual `english-extended`.
        let sw_dir = base.join("stopwords");
        fs::create_dir_all(&sw_dir).unwrap();
        fs::write(sw_dir.join("english"), "a\nthe\ndon't\n").unwrap();
        fs::write(sw_dir.join("README"), "readme text\n").unwrap();
        let sw = StopwordsCorpusReader::new(
            CorpusRoot::from_dir(&sw_dir).unwrap(),
            FileIdSpec::filtered(None::<String>, true, true),
        )
        .unwrap();
        assert_eq!(sw.fileids(), &["english", "english-extended"]);
        let base_en = sw.words(Some(&["english"])).unwrap();
        let ext_en = sw.words(Some(&["english-extended"])).unwrap();
        assert!(!base_en.contains(&"cannot".to_owned()));
        assert!(ext_en.contains(&"cannot".to_owned()));
        assert!(ext_en.contains(&"don\u{2019}t".to_owned()));
        let base_set: BTreeSet<&String> = base_en.as_slice().iter().collect();
        let ext_set: BTreeSet<&String> = ext_en.as_slice().iter().collect();
        assert!(base_set.is_subset(&ext_set));

        // SwadeshCorpusReader.
        let swa_dir = base.join("swadesh");
        fs::create_dir_all(&swa_dir).unwrap();
        fs::write(swa_dir.join("en"), "I\nyou\n").unwrap();
        fs::write(swa_dir.join("fr"), "je\ntu\n").unwrap();
        let swa =
            SwadeshCorpusReader::new(CorpusRoot::from_dir(&swa_dir).unwrap(), FileIdSpec::all())
                .unwrap();
        assert_eq!(
            swa.entries(Some(&["en", "fr"])).unwrap(),
            vec![vec!["I", "je"], vec!["you", "tu"]]
        );

        // CMUDictCorpusReader including blank-line CWE-20 regression parity.
        let cmu_dir = base.join("cmudict");
        fs::create_dir_all(&cmu_dir).unwrap();
        fs::write(
            cmu_dir.join("cmudict"),
            "HELLO 1 HH AH0 L OW1\n   \nACETIC 1 AH0 S EH1 T IH0 K\nACETIC 2 AH0 S IY1 T IH0 K\n",
        )
        .unwrap();
        let cmu = CMUDictCorpusReader::new(
            CorpusRoot::from_dir(&cmu_dir).unwrap(),
            FileIdSpec::list(["cmudict"]),
        )
        .unwrap();
        assert_eq!(cmu.entries().unwrap().len(), 3);
        let d = cmu.dict().unwrap();
        assert_eq!(d["acetic"].len(), 2);
        assert_eq!(d["hello"][0], vec!["HH", "AH0", "L", "OW1"]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn tagged_chunked_conll_and_malformed_input_validation_match_upstream() {
        assert_eq!(
            str2tuple("fly/NN", "/"),
            ("fly".to_owned(), Some("NN".to_owned()))
        );
        assert_eq!(
            str2tuple("a/b/nn", "/"),
            ("a/b".to_owned(), Some("NN".to_owned()))
        );
        assert_eq!(str2tuple("bare", "/"), ("bare".to_owned(), None));
        assert_eq!(tuple2str("fly", Some("NN"), "/").unwrap(), "fly/NN");
        assert_eq!(tuple2str("bare", None, "/").unwrap(), "bare");
        assert!(tuple2str("fly", Some("N/N"), "/").is_err());

        let base = temp_dir("tag_chunk_conll");

        // Tagged fixture matching corpus.doctest regression.
        let tag_dir = base.join("tagged");
        fs::create_dir_all(&tag_dir).unwrap();
        fs::write(
            tag_dir.join("a"),
            "This/det is/verb the/det first/adj sentence/noun ./punc\nHere/det  is/verb  another/adj    sentence/noun ./punc\nNote/verb that/comp you/pron can/verb use/verb any/noun tag/noun set/noun\n\nThis/det is/verb the/det second/adj paragraph/noun ./punc\nword/n without/adj a/det tag/noun :/: hello ./punc\n",
        )
        .unwrap();
        fs::write(
            tag_dir.join("b"),
            "This/det is/verb the/det second/adj file/noun ./punc\n",
        )
        .unwrap();
        let tagged = TaggedCorpusReader::new(
            CorpusRoot::from_dir(&tag_dir).unwrap(),
            FileIdSpec::list(["a", "b"]),
        )
        .unwrap();
        assert_eq!(tagged.words(None).unwrap().len(), 38);
        assert_eq!(tagged.sents(None).unwrap().len(), 6);
        assert_eq!(tagged.paras(None).unwrap().len(), 3);
        let mapped = tagged
            .tagged_words_mapped(Some(&["b"]), |t| t.map(|s| format!("U:{s}")))
            .unwrap();
        assert_eq!(mapped[0], ("This".to_owned(), Some("U:DET".to_owned())));

        // ChunkedCorpusReader + tagstr2tree.
        let chunk_dir = base.join("chunked");
        fs::create_dir_all(&chunk_dir).unwrap();
        fs::write(
            chunk_dir.join("s.pos"),
            "[ Pierre/NNP Vinken/NNP ] ,/, [ 61/CD years/NNS ] old/JJ ./.\n",
        )
        .unwrap();
        let chunked = ChunkedCorpusReader::new(
            CorpusRoot::from_dir(&chunk_dir).unwrap(),
            FileIdSpec::list(["s.pos"]),
        )
        .unwrap();
        let ctrees = chunked.chunked_sents(None).unwrap();
        assert_eq!(ctrees.len(), 1);
        assert_eq!(ctrees[0].label(), "S");
        assert!(matches!(ctrees[0].children()[0], TreeNode::Node(_)));
        assert_eq!(
            chunked.words(None).unwrap(),
            vec!["Pierre", "Vinken", ",", "61", "years", "old", "."]
        );
        assert!(tagstr2tree("[ nested [ bad ] ]", "NP", "S", "/").is_err());
        assert!(tagstr2tree("unclosed [ a/NN", "NP", "S", "/").is_err());

        // ConllCorpusReader & ConllChunkCorpusReader + CWE-20 regression tests.
        let conll_dir = base.join("conll");
        fs::create_dir_all(&conll_dir).unwrap();
        fs::write(
            conll_dir.join("good.conll"),
            "-DOCSTART- -DOCSTART- O\n\nthe DT B-NP-SBJ\ncat NN I-NP-SBJ\n\n",
        )
        .unwrap();
        let good = ConllChunkCorpusReader::new(
            CorpusRoot::from_dir(&conll_dir).unwrap(),
            FileIdSpec::list(["good.conll"]),
            ["NP-SBJ"],
        )
        .unwrap();
        let cwords = good.chunked_words(None, None).unwrap();
        assert_eq!(
            cwords,
            vec![TreeNode::Node(Tree::new(
                "NP-SBJ".to_owned(),
                vec![
                    TreeNode::Leaf(("the".to_owned(), "DT".to_owned())),
                    TreeNode::Leaf(("cat".to_owned(), "NN".to_owned())),
                ]
            ))]
        );

        // Malformed chunk tags rejected.
        for bad_body in ["the DT BADCHUNK\n\n", "the DT X-NP\n\n", "the DT B-\n\n"] {
            fs::write(conll_dir.join("bad.conll"), bad_body).unwrap();
            let bad_reader = ConllChunkCorpusReader::new(
                CorpusRoot::from_dir(&conll_dir).unwrap(),
                FileIdSpec::list(["bad.conll"]),
                ["NP"],
            )
            .unwrap();
            assert!(matches!(
                bad_reader.chunked_words(None, None),
                Err(NltkError::Domain {
                    module: "corpus",
                    ..
                })
            ));
        }

        // Malformed parse tag and valid/invalid SRL tags.
        fs::write(conll_dir.join("bad_parse.conll"), "the DT NOSTAR\n\n").unwrap();
        let bad_parse = ConllCorpusReader::new(
            CorpusRoot::from_dir(&conll_dir).unwrap(),
            FileIdSpec::list(["bad_parse.conll"]),
            &[ConllColumn::Words, ConllColumn::Pos, ConllColumn::Tree],
        )
        .unwrap();
        assert!(matches!(
            bad_parse.parsed_sents(None),
            Err(NltkError::Domain {
                module: "corpus",
                ..
            })
        ));

        fs::write(
            conll_dir.join("srl.conll"),
            "the DT (S* - *\nrun VB *) run (V*)\n\n",
        )
        .unwrap();
        let srl_reader = ConllCorpusReader::with_options(
            CorpusRoot::from_dir(&conll_dir).unwrap(),
            FileIdSpec::list(["srl.conll"]),
            &[
                ConllColumn::Words,
                ConllColumn::Pos,
                ConllColumn::Tree,
                ConllColumn::Srl,
            ],
            ConllOptions::new().with_srl_includes_roleset(false),
        )
        .unwrap();
        assert_eq!(
            srl_reader.srl_spans(None).unwrap(),
            vec![vec![vec![((1, 2), "V".to_owned())]]]
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn bracket_dependency_knbc_xml_and_auxiliary_readers_work_end_to_end() {
        let base = temp_dir("parse_xml_aux");

        // BracketParseCorpusReader (empty top bracket stripped, -NONE- preserved, malformed rejected).
        let bp_dir = base.join("bp");
        fs::create_dir_all(&bp_dir).unwrap();
        fs::write(
            bp_dir.join("t.mrg"),
            "( (S (NP (DT A) (NN dog)) (VP (VBD ran) (S (-NONE- *T*-1))) (. .)) )\n",
        )
        .unwrap();
        let bp = BracketParseCorpusReader::new(
            CorpusRoot::from_dir(&bp_dir).unwrap(),
            FileIdSpec::list(["t.mrg"]),
        )
        .unwrap();
        let trees = bp.parsed_sents(None).unwrap();
        assert_eq!(trees.len(), 1);
        assert_eq!(trees[0].label(), "S");
        assert_eq!(
            bp.words(None).unwrap(),
            vec!["A", "dog", "ran", "*T*-1", "."]
        );
        fs::write(bp_dir.join("bad.mrg"), "(S (NP dog\n").unwrap();
        let bad_bp = BracketParseCorpusReader::new(
            CorpusRoot::from_dir(&bp_dir).unwrap(),
            FileIdSpec::list(["bad.mrg"]),
        )
        .unwrap();
        assert!(matches!(
            bad_bp.parsed_sents(None),
            Err(NltkError::Domain {
                module: "corpus",
                ..
            })
        ));

        // DependencyCorpusReader.
        let dep_dir = base.join("dep");
        fs::create_dir_all(&dep_dir).unwrap();
        fs::write(
            dep_dir.join("s.dp"),
            "Pierre\tNNP\t2\nVinken\tNNP\t3\nwill\tMD\t0\n",
        )
        .unwrap();
        let dep = DependencyCorpusReader::new(
            CorpusRoot::from_dir(&dep_dir).unwrap(),
            FileIdSpec::list(["s.dp"]),
        )
        .unwrap();
        assert_eq!(dep.words(None).unwrap(), vec!["Pierre", "Vinken", "will"]);
        let graphs = dep.parsed_sents(None).unwrap();
        assert_eq!(graphs.len(), 1);
        assert_eq!(graphs[0].to_tree().unwrap().label(), "will");

        // KNBCorpusReader (EUC-JP bytes).
        let knb_dir = base.join("knbc");
        fs::create_dir_all(&knb_dir).unwrap();
        // UTF-8 sample in UTF-8 mode + EUC-JP tested via live zip below.
        fs::write(
            knb_dir.join("KN01"),
            "# S-ID:1\n* 1D\n猫 ねこ 猫 名詞\nは は は 助詞\n* -1D\n寝た ねた 寝る 動詞\nEOS\n",
        )
        .unwrap();
        let knb = KNBCorpusReader::new(
            CorpusRoot::from_dir(&knb_dir).unwrap(),
            FileIdSpec::list(["KN01"]),
        )
        .unwrap();
        assert_eq!(knb.sents(None).unwrap(), vec![vec!["猫", "は", "寝た"]]);
        let knb_trees = knb.parsed_sents(None).unwrap();
        assert_eq!(knb_trees[0].label(), "寝た");
        let knb_graphs = knb.dependency_graphs(None).unwrap();
        assert_eq!(knb_graphs.len(), 1);

        // XMLCorpusReader.
        let xml_dir = base.join("xml");
        fs::create_dir_all(&xml_dir).unwrap();
        fs::write(
            xml_dir.join("play.xml"),
            r#"<?xml version="1.0"?><PLAY><TITLE>Hamlet</TITLE><ACT><SPEAKER>BERNARDO</SPEAKER><LINE>Who&apos;s there?</LINE></ACT></PLAY>"#,
        )
        .unwrap();
        let xr = XMLCorpusReader::new(
            CorpusRoot::from_dir(&xml_dir).unwrap(),
            FileIdSpec::list(["play.xml"]),
        )
        .unwrap();
        let root_el = xr.xml(None).unwrap();
        assert_eq!(root_el.name, "PLAY");
        assert_eq!(
            xr.words(None).unwrap(),
            vec!["Hamlet", "BERNARDO", "Who", "'", "s", "there", "?"]
        );

        // OpinionLexicon, CategorizedSentences, StringCategory, Twitter (local JSON).
        let aux_dir = base.join("aux");
        fs::create_dir_all(&aux_dir).unwrap();
        fs::write(
            aux_dir.join("positive-words.txt"),
            "; header line 1\n; header line 2\n\ngood\ngreat\n",
        )
        .unwrap();
        fs::write(aux_dir.join("negative-words.txt"), "; header\n\nbad\n").unwrap();
        let op = OpinionLexiconCorpusReader::new(
            CorpusRoot::from_dir(&aux_dir).unwrap(),
            FileIdSpec::pattern(r"\w+-words\.txt"),
        )
        .unwrap();
        assert_eq!(op.positive().unwrap(), vec!["good", "great"]);
        assert_eq!(op.negative().unwrap(), vec!["bad"]);

        let cs_dir = base.join("cs");
        fs::create_dir_all(&cs_dir).unwrap();
        fs::write(cs_dir.join("rt.pos"), "great movie !\n").unwrap();
        fs::write(cs_dir.join("rt.neg"), "terrible plot .\n").unwrap();
        let cs = CategorizedSentencesCorpusReader::new(
            CorpusRoot::from_dir(&cs_dir).unwrap(),
            FileIdSpec::pattern(r"rt\.(pos|neg)"),
            CategorySource::Pattern(r"rt\.(pos|neg)".to_owned()),
        )
        .unwrap();
        assert_eq!(cs.categories(None).unwrap(), vec!["neg", "pos"]);
        assert_eq!(
            cs.sents(CorpusFilter::Categories(&["pos"])).unwrap(),
            vec![vec!["great", "movie", "!"]]
        );

        let qc_dir = base.join("qc");
        fs::create_dir_all(&qc_dir).unwrap();
        fs::write(qc_dir.join("train.txt"), "HUM:ind Who was Galileo ?\n").unwrap();
        let qc = StringCategoryCorpusReader::new(
            CorpusRoot::from_dir(&qc_dir).unwrap(),
            FileIdSpec::list(["train.txt"]),
        )
        .unwrap();
        assert_eq!(
            qc.tuples(None).unwrap(),
            vec![("HUM:ind".to_owned(), "Who was Galileo ?".to_owned())]
        );

        let tw_dir = base.join("tw");
        fs::create_dir_all(&tw_dir).unwrap();
        fs::write(
            tw_dir.join("tweets.json"),
            "{\"id\":1,\"text\":\"Hello @alice #rust :)\"}\n",
        )
        .unwrap();
        let tw = TwitterCorpusReader::new(
            CorpusRoot::from_dir(&tw_dir).unwrap(),
            FileIdSpec::list(["tweets.json"]),
        )
        .unwrap();
        assert_eq!(tw.strings(None).unwrap(), vec!["Hello @alice #rust :)"]);
        assert_eq!(
            tw.tokenized(None).unwrap(),
            vec![vec!["Hello", "@alice", "#rust", ":)"]]
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn security_boundaries_block_traversal_symlinks_xxe_redos_and_size_caps() {
        let base = temp_dir("security");
        let corpus_dir = base.join("corpus");
        let outside_dir = base.join("outside");
        fs::create_dir_all(&corpus_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(corpus_dir.join("ok.txt"), "hello world").unwrap();
        fs::write(outside_dir.join("SECRET"), "TOP_SECRET").unwrap();

        #[cfg(unix)]
        {
            let _ =
                std::os::unix::fs::symlink(outside_dir.join("SECRET"), corpus_dir.join("evil.txt"));
            let _ = std::os::unix::fs::symlink(&outside_dir, corpus_dir.join("escape_dir"));
        }

        let reader = PlaintextCorpusReader::new(
            CorpusRoot::from_dir(&corpus_dir).unwrap(),
            FileIdSpec::all(),
        )
        .unwrap();
        // Escaping symlinks were skipped during enumeration.
        assert_eq!(reader.fileids(), &["ok.txt"]);

        // Traversal and absolute fileids are rejected with SecurityViolation(PathTraversal).
        for bad in ["../outside/SECRET", "/etc/passwd", r"sub\..\secret"] {
            let err = reader.raw(Some(&[bad])).unwrap_err();
            assert!(
                matches!(
                    err,
                    NltkError::SecurityViolation {
                        kind: SecurityErrorKind::PathTraversal,
                        ..
                    }
                ),
                "expected PathTraversal for `{bad}`, got {err:?}"
            );
        }

        // Direct read of an escaping symlink via CorpusRoot is blocked with SymlinkEscape.
        #[cfg(unix)]
        {
            let err = reader
                .root()
                .read_bytes("evil.txt", reader.limits())
                .unwrap_err();
            assert!(matches!(
                err,
                NltkError::SecurityViolation {
                    kind: SecurityErrorKind::SymlinkEscape,
                    ..
                }
            ));
        }

        // XXE / DOCTYPE / ENTITY in XMLCorpusReader blocked with UnsafeXml.
        fs::write(
            corpus_dir.join("xxe.xml"),
            r#"<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><root>&xxe;</root>"#,
        )
        .unwrap();
        let xml_reader = XMLCorpusReader::new(
            CorpusRoot::from_dir(&corpus_dir).unwrap(),
            FileIdSpec::list(["xxe.xml"]),
        )
        .unwrap();
        assert!(matches!(
            xml_reader.xml(None),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            })
        ));

        // ReDoS pattern length bound enforced on FileIdSpec::Pattern.
        let tight_redos = CorpusLimits::new().with_redos_limits(RedosLimits {
            max_pattern_len: 8,
            ..RedosLimits::default()
        });
        let redos_err = PlaintextCorpusReader::with_options(
            CorpusRoot::from_dir(&corpus_dir).unwrap(),
            FileIdSpec::pattern("a_very_long_pattern"),
            PlaintextOptions::new().with_limits(tight_redos),
        );
        assert!(matches!(
            redos_err,
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexComplexityExceeded,
                ..
            })
        ));

        // File size ceiling enforced.
        let tight_size = CorpusLimits::new().with_max_file_bytes(4);
        let small_reader = PlaintextCorpusReader::with_options(
            CorpusRoot::from_dir(&corpus_dir).unwrap(),
            FileIdSpec::list(["ok.txt"]),
            PlaintextOptions::new().with_limits(tight_size),
        )
        .unwrap();
        assert!(matches!(
            small_reader.raw(None),
            Err(NltkError::InvalidArgument { .. })
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn live_nltk_data_zip_packages_match_upstream_golden_parity_when_available() {
        let Some(finder) = live_nltk_data_finder() else {
            return;
        };

        // 1. stopwords (including virtual english-extended).
        if has_corpus(&finder, "corpora/stopwords") {
            let sw = loaders::stopwords_with_finder(&finder).unwrap();
            let en = sw.words(Some(&["english"])).unwrap();
            let ext = sw.words(Some(&["english-extended"])).unwrap();
            assert_eq!(en.len(), 198);
            assert!(!en.contains(&"cannot".to_owned()));
            assert!(ext.contains(&"cannot".to_owned()));
        }

        // 2. words & names.
        if has_corpus(&finder, "corpora/words") {
            let wl = loaders::words_with_finder(&finder).unwrap();
            assert_eq!(wl.fileids(), &["en", "en-basic"]);
            assert_eq!(
                &wl.words(Some(&["en"])).unwrap()[..6],
                &["A", "a", "aa", "aal", "aalii", "aam"]
            );
        }
        if has_corpus(&finder, "corpora/names") {
            let nm = loaders::names_with_finder(&finder).unwrap();
            assert_eq!(nm.fileids(), &["female.txt", "male.txt"]);
        }

        // 3. cmudict.
        if has_corpus(&finder, "corpora/cmudict") {
            let cmu = loaders::cmudict_with_finder(&finder).unwrap();
            let cmu_dict = cmu.dict().unwrap();
            assert_eq!(
                cmu_dict["natural"][0],
                vec!["N", "AE1", "CH", "ER0", "AH0", "L"]
            );
            assert_eq!(cmu_dict["tool"][0], vec!["T", "UW1", "L"]);
        }

        // 4. brown (500 files, 15 categories).
        if has_corpus(&finder, "corpora/brown") {
            let br = loaders::brown_with_finder(&finder).unwrap();
            assert_eq!(br.fileids().len(), 500);
            assert_eq!(br.categories(None).unwrap().len(), 15);
            assert_eq!(br.categories(Some(&["ca01"])).unwrap(), vec!["news"]);
            assert_eq!(
                br.categories(Some(&["ca01", "cb01"])).unwrap(),
                vec!["editorial", "news"]
            );
            assert_eq!(
                &br.tagged_words(CorpusFilter::FileIds(&["ca01"])).unwrap()[..2],
                &[
                    ("The".to_owned(), Some("AT".to_owned())),
                    ("Fulton".to_owned(), Some("NP-TL".to_owned())),
                ]
            );
        }

        // 5. gutenberg (Latin-1 files decoded cleanly).
        if has_corpus(&finder, "corpora/gutenberg") {
            let gut = loaders::gutenberg_with_finder(&finder).unwrap();
            assert_eq!(
                &gut.words(Some(&["austen-emma.txt"])).unwrap()[..6],
                &["[", "Emma", "by", "Jane", "Austen", "1816"]
            );
            assert!(!gut.raw(Some(&["chesterton-ball.txt"])).unwrap().is_empty());
        }

        // 6. reuters (10,794 archive entries > 10,000, ISO-8859-2).
        if has_corpus(&finder, "corpora/reuters") {
            let reut = loaders::reuters_with_finder(&finder).unwrap();
            assert_eq!(
                reut.categories(Some(&["training/9865"])).unwrap(),
                vec!["barley", "corn", "grain", "wheat"]
            );
            assert_eq!(
                reut.categories(Some(&["training/9865", "training/9880"]))
                    .unwrap(),
                vec!["barley", "corn", "grain", "money-fx", "wheat"]
            );
            assert!(!reut.raw(Some(&["test/17980"])).unwrap().is_empty());
        }

        // 7. movie_reviews.
        if has_corpus(&finder, "corpora/movie_reviews") {
            let mr = loaders::movie_reviews_with_finder(&finder).unwrap();
            assert_eq!(mr.categories(None).unwrap(), vec!["neg", "pos"]);
            assert_eq!(mr.fileids().len(), 2000);
        }

        // 8. treebank, treebank_chunk, treebank_raw.
        if has_corpus(&finder, "corpora/treebank/combined") {
            let tb = loaders::treebank_with_finder(&finder).unwrap();
            assert_eq!(tb.fileids().len(), 199);
            assert_eq!(
                &tb.words(Some(&["wsj_0003.mrg"])).unwrap()[..6],
                &["A", "form", "of", "asbestos", "once", "used"]
            );
            let tb_chunk = loaders::treebank_chunk_with_finder(&finder).unwrap();
            assert_eq!(tb_chunk.fileids().len(), 199);
            assert!(
                !tb_chunk
                    .chunked_sents(Some(&["wsj_0001.pos"]))
                    .unwrap()
                    .is_empty()
            );
            let tb_raw = loaders::treebank_raw_with_finder(&finder).unwrap();
            assert_eq!(tb_raw.fileids().len(), 199);
        }

        // 9. conll2000 & conll2002.
        if has_corpus(&finder, "corpora/conll2000") {
            let c2000 = loaders::conll2000_with_finder(&finder).unwrap();
            let s0 = c2000.sents(Some(&["train.txt"])).unwrap();
            assert_eq!(
                &s0[0][..6],
                &["Confidence", "in", "the", "pound", "is", "widely"]
            );
        }
        if has_corpus(&finder, "corpora/conll2002") {
            let c2002 = loaders::conll2002_with_finder(&finder).unwrap();
            let esp0 = c2002.sents(Some(&["esp.testa"])).unwrap();
            assert_eq!(&esp0[0][..5], &["Sao", "Paulo", "(", "Brasil", ")"]);
            let ned0 = c2002.sents(Some(&["ned.testa"])).unwrap();
            assert!(!ned0.is_empty());
            assert_ne!(ned0[0][0], "-DOCSTART-");
        }

        // 10. dependency_treebank.
        if has_corpus(&finder, "corpora/dependency_treebank") {
            let dep = loaders::dependency_treebank_with_finder(&finder).unwrap();
            assert_eq!(dep.fileids().len(), 199);
            let dg0 = dep.parsed_sents(Some(&["wsj_0001.dp"])).unwrap();
            assert_eq!(dg0[0].to_tree().unwrap().label(), "will");
        }

        // 11. shakespeare (XML golden parity including dream.xml speakers diff).
        if has_corpus(&finder, "corpora/shakespeare") {
            let sh = loaders::shakespeare_with_finder(&finder).unwrap();
            assert_eq!(sh.fileids().len(), 8);
            let play = sh.xml(Some("dream.xml")).unwrap();
            assert_eq!(play.name, "PLAY");
            assert_eq!(
                play.find("TITLE").unwrap().text_content(),
                "A Midsummer Night's Dream"
            );
            let personae: Vec<String> = play
                .find_all("PERSONAE/PERSONA")
                .into_iter()
                .map(|e| e.text_content())
                .collect();
            let persona_names: BTreeSet<String> = personae
                .iter()
                .map(|p| p.split(',').next().unwrap_or("").to_owned())
                .collect();
            let speakers: BTreeSet<String> = play
                .find_all("*/*/*/SPEAKER")
                .into_iter()
                .map(|e| e.text_content())
                .collect();
            let diff: Vec<String> = speakers.difference(&persona_names).cloned().collect();
            assert_eq!(
                diff,
                vec![
                    "ALL",
                    "COBWEB",
                    "DEMETRIUS",
                    "Fairy",
                    "HERNIA",
                    "LYSANDER",
                    "Lion",
                    "MOTH",
                    "MUSTARDSEED",
                    "Moonshine",
                    "PEASEBLOSSOM",
                    "Prologue",
                    "Pyramus",
                    "Thisbe",
                    "Wall",
                ]
            );
        }

        // 12. knbc (real EUC-JP 4,186 files, first sentence length == 9).
        if has_corpus(&finder, "corpora/knbc") {
            let knb = loaders::knbc_with_finder(&finder).unwrap();
            assert_eq!(knb.fileids().len(), 4186);
            let first_fid = knb.fileids()[0].clone();
            let knb_sents = knb.sents(Some(&[first_fid.as_str()])).unwrap();
            assert_eq!(knb_sents[0].len(), 9);
            assert_eq!(knb_sents[0][1], "携帯");
            let knb_trees = knb.parsed_sents(Some(&[first_fid.as_str()])).unwrap();
            assert_eq!(knb_trees.len(), 1);
        }

        // 13. Auxiliary 6 datasets (swadesh, opinion_lexicon, sentence_polarity, subjectivity, qc, twitter_samples).
        if has_corpus(&finder, "corpora/swadesh") {
            let swa = loaders::swadesh_with_finder(&finder).unwrap();
            assert!(!swa.entries(Some(&["en", "fr"])).unwrap().is_empty());
        }
        if has_corpus(&finder, "corpora/opinion_lexicon") {
            let op = loaders::opinion_lexicon_with_finder(&finder).unwrap();
            assert_eq!(op.negative().unwrap()[0], "2-faced");
        }
        if has_corpus(&finder, "corpora/sentence_polarity") {
            let sp = loaders::sentence_polarity_with_finder(&finder).unwrap();
            assert_eq!(sp.categories(None).unwrap(), vec!["neg", "pos"]);
        }
        if has_corpus(&finder, "corpora/subjectivity") {
            let subj = loaders::subjectivity_with_finder(&finder).unwrap();
            assert_eq!(subj.categories(None).unwrap(), vec!["obj", "subj"]);
        }
        if has_corpus(&finder, "corpora/qc") {
            let qc = loaders::qc_with_finder(&finder).unwrap();
            assert!(!qc.tuples(Some(&["test.txt"])).unwrap().is_empty());
        }
        if has_corpus(&finder, "corpora/twitter_samples") {
            let tw = loaders::twitter_samples_with_finder(&finder).unwrap();
            let neg_strings = tw.strings(Some(&["negative_tweets.json"])).unwrap();
            assert_eq!(neg_strings.len(), 5000);
        }
    }

    #[test]
    fn category_map_rejects_unknown_fileid_and_unknown_category() {
        let base = temp_dir("catmap_err");
        fs::write(base.join("a.txt"), "hello").unwrap();
        fs::write(base.join("cats.txt"), "missing.txt news\n").unwrap();

        let err = CategorizedPlaintextCorpusReader::new(
            CorpusRoot::from_dir(&base).unwrap(),
            FileIdSpec::list(["a.txt"]),
            CategorySource::File {
                fileid: "cats.txt".to_owned(),
                delimiter: None,
            },
        );
        assert!(matches!(err, Err(NltkError::Lookup { .. })));

        let mut map = BTreeMap::new();
        map.insert("a.txt".to_owned(), vec!["news".to_owned()]);
        let ok = CategorizedPlaintextCorpusReader::new(
            CorpusRoot::from_dir(&base).unwrap(),
            FileIdSpec::list(["a.txt"]),
            CategorySource::Map(map),
        )
        .unwrap();
        assert!(matches!(
            ok.fileids_by_categories(&["nonexistent"]),
            Err(NltkError::Lookup { .. })
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn corpus2_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<crate::reader::WordNetCorpusReader>();
        assert_send_sync::<crate::reader::Synset>();
        assert_send_sync::<crate::reader::Lemma>();
        assert_send_sync::<crate::reader::WordNetIc>();
        assert_send_sync::<crate::reader::WordNetICCorpusReader>();
        assert_send_sync::<crate::WordNetLemmatizer>();
        assert_send_sync::<crate::reader::SentiWordNetCorpusReader>();
        assert_send_sync::<crate::reader::SentiSynset>();
        assert_send_sync::<crate::reader::PropBankCorpusReader>();
        assert_send_sync::<crate::reader::NomBankCorpusReader>();
        assert_send_sync::<crate::reader::VerbNetCorpusReader>();
        assert_send_sync::<crate::reader::FrameNetCorpusReader>();
        assert_send_sync::<crate::reader::SemcorCorpusReader>();
    }

    #[test]
    fn wordnet_unit_relations_morphy_similarity_ic_lemmatizer_and_cycle_guards() {
        use crate::WordNetLemmatizer;
        use crate::limits::WordNetLimits;
        use crate::reader::wordnet::{
            ADJ, NOUN, VERB, WORDNET_INF, WordNetCorpusReader, WordNetICCorpusReader, WordNetPos,
            information_content,
        };

        let base = temp_dir("wn_unit");
        let wn_dir = base.join("wn");
        fs::create_dir_all(&wn_dir).unwrap();

        fs::write(
            wn_dir.join("lexnames"),
            "00 adj.all 3\n01 noun.Tops 1\n02 noun.animal 1\n03 verb.motion 2\n",
        )
        .unwrap();
        fs::write(
            wn_dir.join("data.noun"),
            concat!(
                "  WordNet 3.0 Copyright\n",
                "00001000 01 n 01 entity 0 002 ~ 00002000 n 0000 ~ 00002500 n 0000 | root entity\n",
                "00002000 02 n 01 animal 0 003 @ 00001000 n 0000 ~ 00003000 n 0000 ~ 00004000 n 0000 | living animal\n",
                "00002500 02 n 01 pet 0 002 @ 00001000 n 0000 ~ 00003000 n 0000 | tame pet\n",
                "00003000 02 n 02 dog 0 hound 0 002 @ 00002000 n 0000 @ 00002500 n 0000 | domestic canine; \"the dog barked\"\n",
                "00004000 02 n 01 cat 0 001 @ 00002000 n 0000 | feline mammal\n",
                "00005000 01 n 01 u 0 001 @ 00001000 n 0000 | letter u\n",
                "00006000 01 n 01 us 0 001 @ 00001000 n 0000 | united states\n",
            ),
        )
        .unwrap();
        fs::write(
            wn_dir.join("index.noun"),
            concat!(
                "  WordNet 3.0 Copyright\n",
                "entity n 1 1 ~ 1 1 00001000\n",
                "animal n 1 2 @ ~ 1 1 00002000\n",
                "pet n 1 2 @ ~ 1 1 00002500\n",
                "dog n 1 1 @ 1 1 00003000\n",
                "hound n 1 1 @ 1 1 00003000\n",
                "cat n 1 1 @ 1 1 00004000\n",
                "u n 1 1 @ 1 1 00005000\n",
                "us n 1 1 @ 1 1 00006000\n",
            ),
        )
        .unwrap();
        fs::write(
            wn_dir.join("data.verb"),
            concat!(
                "  WordNet 3.0 Copyright\n",
                "00001000 03 v 01 run 0 000 01 + 02 00 | move swiftly\n",
                "00002000 03 v 01 sleep 0 000 01 + 02 00 | rest in slumber\n",
            ),
        )
        .unwrap();
        fs::write(
            wn_dir.join("index.verb"),
            concat!(
                "  WordNet 3.0 Copyright\n",
                "run v 1 0 1 1 00001000\n",
                "sleep v 1 0 1 1 00002000\n",
            ),
        )
        .unwrap();
        fs::write(
            wn_dir.join("data.adj"),
            concat!(
                "  WordNet 3.0 Copyright\n",
                "00001000 00 a 01 good 0 002 ! 00002000 a 0101 & 00003000 s 0000 | desirable\n",
                "00002000 00 a 01 bad 0 001 ! 00001000 a 0101 | undesirable\n",
                "00003000 00 s 01 great 0 001 & 00001000 a 0000 | very good\n",
            ),
        )
        .unwrap();
        fs::write(
            wn_dir.join("index.adj"),
            concat!(
                "  WordNet 3.0 Copyright\n",
                "good a 1 2 ! & 1 1 00001000\n",
                "bad a 1 1 ! 1 1 00002000\n",
                "great a 1 1 & 1 1 00003000\n",
            ),
        )
        .unwrap();
        fs::write(wn_dir.join("noun.exc"), "dogs dog\n").unwrap();
        fs::write(wn_dir.join("verb.exc"), "ran run\n").unwrap();
        fs::write(wn_dir.join("cntlist.rev"), "dog%1:02:00:: 1 42\n").unwrap();

        let wn = WordNetCorpusReader::new(CorpusRoot::from_dir(&wn_dir).unwrap()).unwrap();
        assert_eq!(wn.version(), "3.0");
        assert_eq!(wn.lexnames().len(), 4);

        let dog = wn.synset("dog.n.01").unwrap();
        let cat = wn.synset("cat.n.01").unwrap();
        assert_eq!(dog.definition(), "domestic canine");
        assert_eq!(dog.examples(), &["the dog barked".to_owned()]);
        assert_eq!(dog.lemmas()[0].count(), 42);
        assert_eq!(dog.hypernyms().len(), 2);
        assert_eq!(dog.hypernym_paths().unwrap().len(), 2);
        assert_eq!(dog.max_depth().unwrap(), 2);
        assert_eq!(dog.min_depth().unwrap(), 2);
        assert_eq!(
            dog.lowest_common_hypernyms(&cat, false).unwrap(),
            vec![wn.synset("animal.n.01").unwrap()]
        );

        // Lexical antonym and adjective satellite lookups.
        let good_lem = wn.lemma("good.a.01.good").unwrap();
        assert_eq!(good_lem.antonyms()[0].name(), "bad");
        assert_eq!(
            wn.synset("great.s.01").unwrap().pos(),
            WordNetPos::AdjectiveSatellite
        );
        assert_eq!(wn.synsets("great", Some(ADJ)).unwrap().len(), 1);

        // Path similarities + POS mismatch errors.
        assert!((dog.path_similarity(&dog, true).unwrap().unwrap() - 1.0).abs() < 1e-12);
        assert!((dog.path_similarity(&cat, true).unwrap().unwrap() - (1.0 / 3.0)).abs() < 1e-12);
        assert!(dog.lch_similarity(&cat, true).unwrap().unwrap() > 0.0);
        assert!((dog.wup_similarity(&cat, true).unwrap().unwrap() - (4.0 / 6.0)).abs() < 1e-12);

        let run = wn.synset("run.v.01").unwrap();
        let sleep = wn.synset("sleep.v.01").unwrap();
        assert!(run.path_similarity(&sleep, false).unwrap().is_none());
        assert!(run.path_similarity(&sleep, true).unwrap().is_some());
        assert!(matches!(
            dog.lch_similarity(&run, true),
            Err(NltkError::InvalidArgument { .. })
        ));

        // IC reader + corpus-derived IC + IC similarities.
        let ic_dir = base.join("ic");
        fs::create_dir_all(&ic_dir).unwrap();
        fs::write(
            ic_dir.join("ic-mini.dat"),
            "wnver::test\n1000n 100 ROOT\n2000n 50\n3000n 10\n4000n 10\n",
        )
        .unwrap();
        let ic_reader = WordNetICCorpusReader::new(
            CorpusRoot::from_dir(&ic_dir).unwrap(),
            FileIdSpec::list(["ic-mini.dat"]),
        )
        .unwrap();
        let ic = ic_reader.ic("ic-mini.dat").unwrap();
        assert!(
            (information_content(&wn.synset("entity.n.01").unwrap(), &ic).unwrap() - 0.0).abs()
                < 1e-12
        );
        assert!(dog.res_similarity(&cat, &ic).unwrap() > 0.0);
        assert!((dog.jcn_similarity(&dog, &ic).unwrap() - WORDNET_INF).abs() < 1e-12);
        assert!(dog.jcn_similarity(&cat, &ic).unwrap() > 0.0);
        assert!(dog.lin_similarity(&cat, &ic).unwrap() > 0.0);
        // Zero-denominator Lin similarity returns 0.0 safely (entity vs entity -> ic=0).
        let entity = wn.synset("entity.n.01").unwrap();
        assert_eq!(entity.lin_similarity(&entity, &ic).unwrap(), 0.0);
        // Missing verb IC entry triggers InvalidArgument on root_count == 0.
        assert!(matches!(run.res_similarity(&sleep, &ic), Ok(0.0)));
        let built_ic = wn.ic(["dog", "cat", "dog", "u"], false, 1.0).unwrap();
        assert!(dog.res_similarity(&cat, &built_ic).unwrap() > 0.0);

        // Morphy + WordNetLemmatizer parity (shortest candidate: "us" -> "u", unknown unchanged).
        assert_eq!(
            wn.morphy("dogs", Some(NOUN), true).unwrap().as_deref(),
            Some("dog")
        );
        assert_eq!(
            wn.morphy("ran", Some(VERB), true).unwrap().as_deref(),
            Some("run")
        );
        let lemmatizer = WordNetLemmatizer::new(wn.clone());
        assert_eq!(lemmatizer.lemmatize("us", NOUN).unwrap(), "u");
        assert_eq!(lemmatizer.lemmatize_default("dogs").unwrap(), "dog");
        assert_eq!(
            lemmatizer.lemmatize("Anythinggoeszxcv", NOUN).unwrap(),
            "Anythinggoeszxcv"
        );

        // Morphy input length ceiling rejected with InvalidArgument.
        let long_word = "a".repeat(300);
        assert!(matches!(
            wn.morphy(&long_word, Some(NOUN), true),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Adversarial cyclic WordNet hypernym graph blocked with NltkError::Domain.
        let cyc_dir = base.join("wn_cycle");
        fs::create_dir_all(&cyc_dir).unwrap();
        fs::write(cyc_dir.join("lexnames"), "00 noun.Tops 1\n").unwrap();
        fs::write(
            cyc_dir.join("data.noun"),
            "00001000 00 n 01 alpha 0 001 @ 00002000 n 0000 | a\n00002000 00 n 01 beta 0 001 @ 00001000 n 0000 | b\n",
        )
        .unwrap();
        fs::write(
            cyc_dir.join("index.noun"),
            "alpha n 1 1 @ 1 1 00001000\nbeta n 1 1 @ 1 1 00002000\n",
        )
        .unwrap();
        let tight = CorpusLimits::new().with_wordnet_limits(
            WordNetLimits::new()
                .with_max_closure_depth(8)
                .with_max_paths(4),
        );
        let cyc_wn = WordNetCorpusReader::with_options(
            CorpusRoot::from_dir(&cyc_dir).unwrap(),
            None,
            None,
            tight,
        )
        .unwrap();
        let alpha = cyc_wn.synset("alpha.n.01").unwrap();
        assert!(matches!(
            alpha.max_depth(),
            Err(NltkError::Domain {
                module: "wordnet",
                ..
            })
        ));
        assert!(matches!(
            alpha.hypernym_paths(),
            Err(NltkError::Domain {
                module: "wordnet",
                ..
            })
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn structured_lexical_readers_unit_and_security_boundaries() {
        use crate::reader::framenet::FrameNetCorpusReader;
        use crate::reader::nombank::{NomBankCorpusReader, NombankInstance};
        use crate::reader::propbank::{PropBankCorpusReader, PropbankInstance, PropbankPointer};
        use crate::reader::semcor::{SemcorCorpusReader, SemcorTagMode};
        use crate::reader::sentiwordnet::SentiWordNetCorpusReader;
        use crate::reader::verbnet::VerbNetCorpusReader;
        use crate::reader::wordnet::NOUN;

        let base = temp_dir("struct_lex");

        // 1. SentiWordNet standalone + score validation.
        let swn_dir = base.join("swn");
        fs::create_dir_all(&swn_dir).unwrap();
        fs::write(
            swn_dir.join("swn.txt"),
            "# header\nn\t00001740\t0.25\t0.125\tentity#1\tgloss\n\t\t\t\t\t\n",
        )
        .unwrap();
        let swn = SentiWordNetCorpusReader::new(
            CorpusRoot::from_dir(&swn_dir).unwrap(),
            FileIdSpec::list(["swn.txt"]),
        )
        .unwrap();
        assert_eq!(swn.len(), 1);
        let ss = swn.senti_synset_by_pos_and_offset(NOUN, 1740).unwrap();
        assert!((ss.pos_score() - 0.25).abs() < 1e-12);
        assert!((ss.neg_score() - 0.125).abs() < 1e-12);
        assert!((ss.obj_score() - 0.625).abs() < 1e-12);

        fs::write(
            swn_dir.join("bad_swn.txt"),
            "n\t00001740\t0.8\t0.5\tentity#1\tsum exceeds 1\n",
        )
        .unwrap();
        assert!(matches!(
            SentiWordNetCorpusReader::new(
                CorpusRoot::from_dir(&swn_dir).unwrap(),
                FileIdSpec::list(["bad_swn.txt"]),
            ),
            Err(NltkError::Domain { .. })
        ));

        // 2. PropBank & NomBank CWE-248 + opt-in DOCTYPE + internal-subset XXE block.
        assert!(PropbankInstance::parse("wsj.mrg X 16 gold rise.01 vp--a 16:0-rel", true).is_err());
        assert!(PropbankInstance::parse("wsj.mrg 0 16 gold rise.01 xxxxx 16:0-rel", true).is_err());
        assert!(NombankInstance::parse("wsj.mrg 0 XX rise 01 16:0-rel BADARG", true).is_err());

        let ptr = PropbankPointer::parse("22:1,24:0,25:1*27:0").unwrap();
        assert_eq!(ptr.to_string(), "22:1,24:0,25:1*27:0");

        let pb_dir = base.join("pb");
        fs::create_dir_all(pb_dir.join("frames")).unwrap();
        fs::write(
            pb_dir.join("prop.txt"),
            "wsj/00/wsj_0001.mrg 0 1 gold turn.01 vp--a 0:1-ARG0 1:0-rel\n",
        )
        .unwrap();
        fs::write(pb_dir.join("verbs.txt"), "turn\n").unwrap();
        fs::write(
            pb_dir.join("frames/turn.xml"),
            "<!DOCTYPE frameset SYSTEM \"frameset.dtd\">\n<frameset><predicate lemma=\"turn\"><roleset id=\"turn.01\" name=\"rotate\"><roles><role n=\"0\" descr=\"turner\"/></roles></roleset></predicate></frameset>\n",
        )
        .unwrap();
        fs::write(
            pb_dir.join("frames/xxe.xml"),
            "<!DOCTYPE frameset [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><frameset><predicate><roleset id=\"xxe.01\">&xxe;</roleset></predicate></frameset>\n",
        )
        .unwrap();
        let pb = PropBankCorpusReader::new(
            CorpusRoot::from_dir(&pb_dir).unwrap(),
            "prop.txt",
            FileIdSpec::pattern(r"frames/.*\.xml"),
            Some("verbs.txt".to_owned()),
        )
        .unwrap();
        assert_eq!(pb.verbs().unwrap(), vec!["turn"]);
        assert_eq!(pb.instances(None).unwrap()[0].fileid, "wsj_0001.mrg");
        assert_eq!(pb.roleset("turn.01").unwrap().roles[0].descr, "turner");
        assert!(matches!(
            pb.roleset("xxe.01"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            })
        ));

        let nb_dir = base.join("nb");
        fs::create_dir_all(nb_dir.join("frames")).unwrap();
        fs::write(
            nb_dir.join("nombank.1.0"),
            "wsj/00/wsj_0005.mrg 0 1 % 01 1:0-rel 0:1-ARG1\n",
        )
        .unwrap();
        fs::write(nb_dir.join("nombank.1.0.words"), "%\n").unwrap();
        fs::write(
            nb_dir.join("frames/%.xml"),
            "<!DOCTYPE frameset SYSTEM \"frameset.dtd\">\n<frameset><predicate lemma=\"%\"><roleset id=\"perc-sign.01\"><roles><role n=\"1\" descr=\"part\"/></roles></roleset></predicate></frameset>\n",
        )
        .unwrap();
        let nb = NomBankCorpusReader::new(
            CorpusRoot::from_dir(&nb_dir).unwrap(),
            "nombank.1.0",
            FileIdSpec::pattern(r"frames/.*\.xml"),
            Some("nombank.1.0.words".to_owned()),
        )
        .unwrap();
        assert_eq!(nb.instances(None).unwrap()[0].roleset(), "perc-sign.01");
        assert_eq!(nb.roleset("perc-sign.01").unwrap().roles[0].descr, "part");

        // 3. VerbNet dash-style shortid/longid regression + version validation.
        let vn_dir = base.join("vn");
        fs::create_dir_all(&vn_dir).unwrap();
        fs::write(
            vn_dir.join("act-114.xml"),
            r#"<!DOCTYPE VNCLASS SYSTEM "vn_class-3.dtd">
<VNCLASS ID="act-114" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <MEMBERS><MEMBER name="act" wn="act%2:41:00"/></MEMBERS>
  <THEMROLES><THEMROLE type="Agent"><SELRESTRS><SELRESTR Value="+" type="animate"/></SELRESTRS></THEMROLE></THEMROLES>
  <FRAMES><FRAME><DESCRIPTION primary="NP V" secondary=""/><EXAMPLES><EXAMPLE>John acted.</EXAMPLE></EXAMPLES><SYNTAX><NP value="Agent"/><VERB/></SYNTAX><SEMANTICS><PRED value="do"><ARGS><ARG type="Event" value="E"/><ARG type="ThemRole" value="Agent"/></ARGS></PRED></SEMANTICS></FRAME></FRAMES>
  <SUBCLASSES><VNSUBCLASS ID="act-114-1"><MEMBERS><MEMBER name="behave" wn="behave%2:29:00"/></MEMBERS><THEMROLES/><FRAMES/><SUBCLASSES/></VNSUBCLASS></SUBCLASSES>
</VNCLASS>"#,
        )
        .unwrap();
        let vn = VerbNetCorpusReader::with_options(
            CorpusRoot::from_dir(&vn_dir).unwrap(),
            FileIdSpec::pattern(r".*\.xml"),
            "3.3",
            CorpusLimits::default(),
        )
        .unwrap();
        assert_eq!(vn.longid("114-1").unwrap(), "act-114-1");
        assert_eq!(vn.shortid("act-114-1").unwrap(), "114-1");
        assert_eq!(
            vn.classids(Some("behave"), None, None, None).unwrap(),
            vec!["act-114-1"]
        );
        assert!(vn.pprint("114").unwrap().contains("John acted."));
        assert!(matches!(
            VerbNetCorpusReader::with_options(
                CorpusRoot::from_dir(&vn_dir).unwrap(),
                FileIdSpec::pattern(r".*\.xml"),
                "4.0",
                CorpusLimits::default(),
            ),
            Err(NltkError::InvalidArgument { .. })
        ));

        // 4. FrameNet CWE-22/59 path traversal + symlink escape + strict XML.
        let fn_dir = base.join("fn");
        let outside_dir = base.join("outside_fn");
        fs::create_dir_all(fn_dir.join("frame")).unwrap();
        fs::create_dir_all(fn_dir.join("lu")).unwrap();
        fs::create_dir_all(fn_dir.join("fulltext")).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(
            fn_dir.join("frameIndex.xml"),
            r#"<?xml version="1.0"?><frameIndex><frame ID="42" name="TestFrame"/></frameIndex>"#,
        )
        .unwrap();
        fs::write(
            fn_dir.join("frame/TestFrame.xml"),
            r#"<?xml version="1.0"?><frame xmlns="http://framenet.icsi.berkeley.edu" ID="42" name="TestFrame"><definition>&lt;def-root&gt;A test frame.&lt;/def-root&gt;</definition><FE ID="1" name="Agent" abbrev="Agt" coreType="Core"><definition>Actor</definition></FE></frame>"#,
        )
        .unwrap();
        fs::write(
            outside_dir.join("pwn.xml"),
            r#"<?xml version="1.0"?><frame ID="99" name="pwned"><definition>secret</definition></frame>"#,
        )
        .unwrap();
        #[cfg(unix)]
        {
            let _ = std::os::unix::fs::symlink(
                outside_dir.join("pwn.xml"),
                fn_dir.join("frame/evil_link.xml"),
            );
        }
        let fn_reader = FrameNetCorpusReader::new(CorpusRoot::from_dir(&fn_dir).unwrap()).unwrap();
        let tf = fn_reader.frame("42").unwrap();
        assert_eq!(tf.name, "TestFrame");
        assert_eq!(tf.definition, "A test frame.");
        assert!(tf.fe.contains_key("Agent"));

        for bad in ["../outside_fn/pwn", "C:evil", "a/b", r"a\b"] {
            assert!(
                matches!(
                    fn_reader.frame_by_name(bad),
                    Err(NltkError::SecurityViolation {
                        kind: SecurityErrorKind::PathTraversal,
                        ..
                    })
                ),
                "expected PathTraversal for `{bad}`"
            );
        }
        #[cfg(unix)]
        {
            assert!(matches!(
                fn_reader.frame_by_name("evil_link"),
                Err(NltkError::SecurityViolation {
                    kind: SecurityErrorKind::SymlinkEscape,
                    ..
                })
            ));
        }

        // 5. SemCor strict XML (blocks DOCTYPE) + tagging modes.
        let sc_dir = base.join("sc");
        fs::create_dir_all(&sc_dir).unwrap();
        fs::write(
            sc_dir.join("br-a01.xml"),
            r#"<contextfile><context><p><s snum="1"><wf pos="DT">The</wf><wf pos="NNP" lemma="group" wnsn="1" lexsn="1:03:00::" pn="group">Fulton_County</wf><punc>.</punc></s></p></context></contextfile>"#,
        )
        .unwrap();
        fs::write(
            sc_dir.join("evil.xml"),
            r#"<!DOCTYPE ctx SYSTEM "ctx.dtd"><contextfile/>"#,
        )
        .unwrap();
        let sc = SemcorCorpusReader::new(
            CorpusRoot::from_dir(&sc_dir).unwrap(),
            FileIdSpec::list(["br-a01.xml", "evil.xml"]),
        )
        .unwrap();
        assert_eq!(
            sc.words(Some(&["br-a01.xml"])).unwrap(),
            vec!["The", "Fulton", "County", "."]
        );
        let tagged = sc
            .tagged_chunks(Some(&["br-a01.xml"]), SemcorTagMode::Both)
            .unwrap();
        assert_eq!(tagged[1].label(), "group.n.01");
        assert!(matches!(
            sc.xml("evil.xml"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            })
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn live_wordnet_omw_ic_and_lemmatizer_golden_parity_when_available() {
        use crate::WordNetLemmatizer;
        use crate::reader::wordnet::{ADJ, ADJ_SAT, NOUN, VERB, WORDNET_INF};

        let Some(finder) = live_nltk_data_finder() else {
            return;
        };

        // WordNet 3.0 + optional IC + optional OMW-1.4.
        if has_corpus(&finder, "corpora/wordnet") {
            let wn = loaders::wordnet_with_finder(&finder).unwrap();
            assert_eq!(wn.version(), "3.0");
            assert_eq!(wn.synsets("dog", None).unwrap().len(), 8);
            let dog = wn.synset("dog.n.01").unwrap();
            let cat = wn.synset("cat.n.01").unwrap();
            assert_eq!(
                dog.lemma_names(),
                vec!["dog", "domestic_dog", "Canis_familiaris"]
            );
            assert_eq!(
                wn.synset_from_pos_and_offset(NOUN, 4_543_158)
                    .unwrap()
                    .name(),
                "wagon.n.01"
            );
            assert_eq!(
                wn.synset_from_sense_key("driving%1:04:03::")
                    .unwrap()
                    .name(),
                "drive.n.06"
            );
            let eat = wn.lemma("eat.v.03.eat").unwrap();
            assert_eq!(eat.synset().name(), "feed.v.06");
            assert_eq!(eat.key(), Some("eat%2:34:02::"));
            assert_eq!(eat.count(), 4);

            // Lexical relations.
            let vocal = wn.lemma("vocal.a.01.vocal").unwrap();
            assert_eq!(vocal.derivationally_related_forms()[0].name(), "vocalize");
            assert_eq!(vocal.pertainyms()[0].name(), "voice");
            assert_eq!(vocal.antonyms()[0].name(), "instrumental");

            // Issue #3399: pos='a' includes heads and satellites; pos='s' returns only satellites.
            let good_a = wn.synsets("good", Some(ADJ)).unwrap();
            assert!(good_a.iter().any(|s| s.pos() == ADJ));
            assert!(good_a.iter().any(|s| s.pos() == ADJ_SAT));
            let good_s = wn.synsets("good", Some(ADJ_SAT)).unwrap();
            assert!(!good_s.is_empty());
            assert!(good_s.iter().all(|s| s.pos() == ADJ_SAT));

            // LCH (use_min_depth false vs true).
            let pol = wn.synset("policeman.n.01").unwrap();
            let chef = wn.synset("chef.n.01").unwrap();
            assert_eq!(
                pol.lowest_common_hypernyms(&chef, false).unwrap()[0].name(),
                "person.n.01"
            );
            assert_eq!(
                pol.lowest_common_hypernyms(&chef, true).unwrap()[0].name(),
                "organism.n.01"
            );

            // Path & IC similarity golden values.
            assert!((dog.path_similarity(&cat, true).unwrap().unwrap() - 0.2).abs() < 1e-6);
            assert!((dog.lch_similarity(&cat, true).unwrap().unwrap() - 2.028_148).abs() < 1e-3);
            assert!((dog.wup_similarity(&cat, true).unwrap().unwrap() - 0.857_143).abs() < 1e-3);

            let hit = wn.synset("hit.v.01").unwrap();
            let slap = wn.synset("slap.v.01").unwrap();
            assert!(
                (hit.path_similarity(&slap, true).unwrap().unwrap() - (1.0 / 7.0)).abs() < 1e-6
            );
            assert!((hit.lch_similarity(&slap, true).unwrap().unwrap() - 1.312_186).abs() < 1e-3);
            assert!((hit.wup_similarity(&slap, true).unwrap().unwrap() - 0.25).abs() < 1e-6);
            assert!(hit.path_similarity(&slap, false).unwrap().is_none());
            assert!(hit.lch_similarity(&slap, false).unwrap().is_none());
            assert!(hit.wup_similarity(&slap, false).unwrap().is_none());

            if has_corpus(&finder, "corpora/wordnet_ic") {
                let wnic = loaders::wordnet_ic_with_finder(&finder).unwrap();
                let brown_ic = wnic.ic("ic-brown.dat").unwrap();
                let semcor_ic = wnic.ic("ic-semcor.dat").unwrap();
                assert!((dog.res_similarity(&cat, &brown_ic).unwrap() - 7.911_666).abs() < 1e-3);
                assert!((dog.jcn_similarity(&cat, &brown_ic).unwrap() - 0.449_775).abs() < 1e-3);
                assert!((dog.lin_similarity(&cat, &semcor_ic).unwrap() - 0.886_329).abs() < 1e-3);

                // Bug 382: JCN zero-denominator returns WORDNET_INF.
                let tow = wn.synset("tow.v.01").unwrap();
                let shlep = wn.synset("shlep.v.02").unwrap();
                assert!(
                    (tow.jcn_similarity(&shlep, &brown_ic).unwrap() - WORDNET_INF).abs() < 1e-6
                );
            }

            // Morphy & WordNetLemmatizer golden parity.
            assert_eq!(
                wn.morphy("dogs", None, true).unwrap().as_deref(),
                Some("dog")
            );
            assert_eq!(
                wn.morphy("churches", None, true).unwrap().as_deref(),
                Some("church")
            );
            assert_eq!(
                wn.morphy("aardwolves", None, true).unwrap().as_deref(),
                Some("aardwolf")
            );
            assert_eq!(
                wn.morphy("abaci", None, true).unwrap().as_deref(),
                Some("abacus")
            );
            assert_eq!(
                wn.morphy("denied", Some(VERB), true).unwrap().as_deref(),
                Some("deny")
            );
            assert!(wn.morphy("book", Some(ADJ), true).unwrap().is_none());

            let wnl = WordNetLemmatizer::new(wn.clone());
            assert_eq!(wnl.lemmatize("us", NOUN).unwrap(), "u");
            assert_eq!(wnl.lemmatize_default("dogs").unwrap(), "dog");
            assert_eq!(
                wnl.lemmatize_default("Anythinggoeszxcv").unwrap(),
                "Anythinggoeszxcv"
            );

            // OMW-1.4 multilingual parity.
            if has_corpus(&finder, "corpora/omw-1.4") {
                assert_eq!(wn.langs().len(), 32);
                let jpn_dog: Vec<String> = wn
                    .synsets_in_lang("犬", None, "jpn")
                    .unwrap()
                    .into_iter()
                    .map(|s| s.name().to_owned())
                    .collect();
                assert_eq!(jpn_dog, vec!["dog.n.01", "spy.n.01"]);
                assert_eq!(
                    dog.lemma_names_in_lang("ita").unwrap(),
                    vec!["Canis_familiaris", "cane"]
                );
                assert_eq!(
                    wn.lemmas_in_lang("Londres", None, "fra").unwrap(),
                    wn.lemmas_in_lang("londres", None, "fra").unwrap()
                );
                let mut slv_names = wn
                    .synset("about-face.n.02")
                    .unwrap()
                    .lemma_names_in_lang("slv")
                    .unwrap();
                slv_names.sort();
                assert_eq!(
                    slv_names,
                    vec![
                        "popoln_obrat",
                        "popolna_sprememba_v_mišljenju",
                        "preobrat",
                        "preobrat_v_mišljenju",
                    ]
                );
            }
        }

        // WordNet 3.1 + 3.0 -> 3.1 OMW mapping parity.
        if has_corpus(&finder, "corpora/wordnet31") {
            let wn31 = loaders::wordnet31_with_finder(&finder).unwrap();
            assert_eq!(wn31.version(), "3.1");
            assert_eq!(wn31.synset("restrain.v.01").unwrap().hyponyms().len(), 8);
            if has_corpus(&finder, "corpora/omw-1.4") && has_corpus(&finder, "corpora/wordnet") {
                assert!(
                    !wn31
                        .synset("dog.n.01")
                        .unwrap()
                        .lemma_names_in_lang("ita")
                        .unwrap()
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn live_structured_lexical_corpora_golden_parity_when_available() {
        use crate::reader::semcor::SemcorTagMode;
        use crate::reader::wordnet::ADJ;

        let Some(finder) = live_nltk_data_finder() else {
            return;
        };

        // 1. SentiWordNet.
        if has_corpus(&finder, "corpora/sentiwordnet") {
            let swn = loaders::sentiwordnet_with_finder(&finder).unwrap();
            assert_eq!(swn.len(), 117_659);
            let breakdown = swn.senti_synset("breakdown.n.03").unwrap().unwrap();
            assert!((breakdown.pos_score() - 0.0).abs() < 1e-12);
            assert!((breakdown.neg_score() - 0.25).abs() < 1e-12);
            assert!((breakdown.obj_score() - 0.75).abs() < 1e-12);
            let happy0 = &swn.senti_synsets("happy", Some(ADJ)).unwrap()[0];
            assert!((happy0.pos_score() - 0.875).abs() < 1e-12);
            assert!((happy0.neg_score() - 0.0).abs() < 1e-12);
            assert!((happy0.obj_score() - 0.125).abs() < 1e-12);
        }

        // 2. PropBank + Treebank parse tree resolution.
        if has_corpus(&finder, "corpora/propbank")
            && has_corpus(&finder, "corpora/treebank/combined")
        {
            let pb = loaders::propbank_with_finder(&finder).unwrap();
            assert_eq!(pb.verbs().unwrap()[0], "abandon");
            let pb_instances = pb.instances(None).unwrap();
            let inst103 = &pb_instances[103];
            assert_eq!(inst103.fileid, "wsj_0004.mrg");
            assert_eq!(inst103.sentnum, 8);
            assert_eq!(inst103.wordnum, 16);
            assert_eq!(inst103.tagger, "gold");
            assert_eq!(inst103.roleset, "rise.01");
            assert_eq!(inst103.inflection.to_string(), "vp--a");
            let tree103 = pb.tree_for(inst103).unwrap().unwrap();
            assert_eq!(
                inst103.predicate.treepos(&tree103).unwrap().as_slice(),
                &[4, 0]
            );
            assert_eq!(inst103.predicate.select(&tree103).unwrap().label(), "VBD");
            let inst6 = &pb_instances[6];
            assert_eq!(inst6.roleset, "expose.01");
            let tree6 = pb.tree_for(inst6).unwrap().unwrap();
            let chain_tree = inst6.arguments[2].0.select(&tree6).unwrap();
            assert_eq!(chain_tree.label(), "*CHAIN*");
            let turn01 = pb.roleset("turn.01").unwrap();
            assert_eq!(turn01.roles.len(), 3);
            assert_eq!(turn01.roles[0].descr, "turner");
        }

        // 3. VerbNet 2.1 and VerbNet 3.x roundtrip parity.
        if has_corpus(&finder, "corpora/verbnet") {
            let vn21 = loaders::verbnet_with_finder(&finder).unwrap();
            assert_eq!(vn21.fileids().len(), 237);
            for cid in vn21.classids(None, None, None, None).unwrap() {
                let sid = vn21.shortid(&cid).unwrap();
                assert_eq!(vn21.longid(&sid).unwrap(), cid);
            }
        }
        if has_corpus(&finder, "corpora/verbnet3") {
            let vn3 = loaders::verbnet3_with_finder(&finder).unwrap();
            assert_eq!(vn3.fileids().len(), 325);
            for cid in vn3.classids(None, None, None, None).unwrap() {
                let sid = vn3.shortid(&cid).unwrap();
                assert_eq!(vn3.longid(&sid).unwrap(), cid);
            }
        }

        // 4. FrameNet 1.7 on-demand XML loading.
        if has_corpus(&finder, "corpora/framenet_v17") {
            let fn17 = loaders::framenet_with_finder(&finder).unwrap();
            let arrest = fn17.frame_by_id(202).unwrap();
            assert_eq!(arrest.name, "Arrest");
            assert_eq!(arrest.fe.len(), 12);
            assert_eq!(arrest.lex_units.len(), 11);
            let lu256 = fn17.lu(256).unwrap();
            assert_eq!(lu256.name, "foresee.v");
            assert_eq!(lu256.frame_name, "Expectation");
            assert_eq!(lu256.lexemes[0].name, "foresee");
            let crim_frames = fn17.frames(Some("(?i)crim")).unwrap();
            assert!(
                crim_frames
                    .iter()
                    .any(|f| f.id == 200 && f.name == "Criminal_process")
            );
            let bell_docs = fn17.docs(Some("BellRinging")).unwrap();
            assert_eq!(bell_docs[0].metadata.corp_name, "PropBank");
            assert!(!bell_docs[0].sentences.is_empty());
        }

        // 5. NomBank 1.0 (114,574 instances, 4,704 nouns, 4,705 XML, perc-sign.01 -> frames/%.xml).
        if has_corpus(&finder, "corpora/nombank.1.0") {
            let nb = loaders::nombank_with_finder(&finder).unwrap();
            assert_eq!(nb.fileids().len(), 4705);
            assert_eq!(nb.nouns().unwrap().len(), 4704);
            let nb_instances = nb.instances(None).unwrap();
            assert_eq!(nb_instances.len(), 114_574);
            assert_eq!(nb_instances[0].roleset(), "perc-sign.01");
            assert_eq!(nb.roleset("perc-sign.01").unwrap().id, "perc-sign.01");
        }

        // 6. SemCor + WordNet sense resolution.
        if has_corpus(&finder, "corpora/semcor") {
            let sc = loaders::semcor_with_finder(&finder).unwrap();
            assert_eq!(sc.fileids().len(), 352);
            let first_sc = sc.fileids()[0].clone();
            let sc_sents = sc.sents(Some(&[first_sc.as_str()])).unwrap();
            assert!(!sc_sents.is_empty());
            assert_eq!(sc_sents[0][0], "The");
            let sc_tagged = sc
                .tagged_sents(Some(&[first_sc.as_str()]), SemcorTagMode::Both)
                .unwrap();
            assert_eq!(sc_tagged.len(), sc_sents.len());
        }
    }
}
