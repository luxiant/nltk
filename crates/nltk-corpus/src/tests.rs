#[cfg(test)]
mod suite {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};

    use nltk_core::tree::{Tree, TreeNode};
    use nltk_infra::collections::{LazyMap, LazySequence, LazySubsequence};
    use nltk_infra::data::DataFinder;
    use nltk_infra::redos::{BoundedRegex, RedosLimits};
    use nltk_infra::{NltkError, SecurityErrorKind};
    use nltk_text::tokenize::LineTokenizer;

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
        let collected: Vec<String> = iter.collect::<nltk_infra::Result<Vec<_>>>().unwrap();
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
        let packages_root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../nltk-original/nltk_data/packages");
        if !packages_root.join("corpora/brown.zip").is_file() {
            // Skip live corpus archive assertions when external reference data is absent.
            return;
        }

        let finder = DataFinder::new(vec![packages_root]);

        // 1. stopwords (including virtual english-extended).
        let sw = loaders::stopwords_with_finder(&finder).unwrap();
        let en = sw.words(Some(&["english"])).unwrap();
        let ext = sw.words(Some(&["english-extended"])).unwrap();
        assert_eq!(en.len(), 198);
        assert!(!en.contains(&"cannot".to_owned()));
        assert!(ext.contains(&"cannot".to_owned()));

        // 2. words & names.
        let wl = loaders::words_with_finder(&finder).unwrap();
        assert_eq!(wl.fileids(), &["en", "en-basic"]);
        assert_eq!(
            &wl.words(Some(&["en"])).unwrap()[..6],
            &["A", "a", "aa", "aal", "aalii", "aam"]
        );
        let nm = loaders::names_with_finder(&finder).unwrap();
        assert_eq!(nm.fileids(), &["female.txt", "male.txt"]);

        // 3. cmudict.
        let cmu = loaders::cmudict_with_finder(&finder).unwrap();
        let cmu_dict = cmu.dict().unwrap();
        assert_eq!(
            cmu_dict["natural"][0],
            vec!["N", "AE1", "CH", "ER0", "AH0", "L"]
        );
        assert_eq!(cmu_dict["tool"][0], vec!["T", "UW1", "L"]);

        // 4. brown (500 files, 15 categories).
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

        // 5. gutenberg (Latin-1 files decoded cleanly).
        let gut = loaders::gutenberg_with_finder(&finder).unwrap();
        assert_eq!(
            &gut.words(Some(&["austen-emma.txt"])).unwrap()[..6],
            &["[", "Emma", "by", "Jane", "Austen", "1816"]
        );
        assert!(!gut.raw(Some(&["chesterton-ball.txt"])).unwrap().is_empty());

        // 6. reuters (10,794 archive entries > 10,000, ISO-8859-2).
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

        // 7. movie_reviews.
        let mr = loaders::movie_reviews_with_finder(&finder).unwrap();
        assert_eq!(mr.categories(None).unwrap(), vec!["neg", "pos"]);
        assert_eq!(mr.fileids().len(), 2000);

        // 8. treebank, treebank_chunk, treebank_raw.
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

        // 9. conll2000 & conll2002.
        let c2000 = loaders::conll2000_with_finder(&finder).unwrap();
        let s0 = c2000.sents(Some(&["train.txt"])).unwrap();
        assert_eq!(
            &s0[0][..6],
            &["Confidence", "in", "the", "pound", "is", "widely"]
        );
        let c2002 = loaders::conll2002_with_finder(&finder).unwrap();
        let esp0 = c2002.sents(Some(&["esp.testa"])).unwrap();
        assert_eq!(&esp0[0][..5], &["Sao", "Paulo", "(", "Brasil", ")"]);
        let ned0 = c2002.sents(Some(&["ned.testa"])).unwrap();
        assert!(!ned0.is_empty());
        assert_ne!(ned0[0][0], "-DOCSTART-");

        // 10. dependency_treebank.
        let dep = loaders::dependency_treebank_with_finder(&finder).unwrap();
        assert_eq!(dep.fileids().len(), 199);
        let dg0 = dep.parsed_sents(Some(&["wsj_0001.dp"])).unwrap();
        assert_eq!(dg0[0].to_tree().unwrap().label(), "will");

        // 11. shakespeare (XML golden parity including dream.xml speakers diff).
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

        // 12. knbc (real EUC-JP 4,186 files, first sentence length == 9).
        let knb = loaders::knbc_with_finder(&finder).unwrap();
        assert_eq!(knb.fileids().len(), 4186);
        let first_fid = knb.fileids()[0].clone();
        let knb_sents = knb.sents(Some(&[first_fid.as_str()])).unwrap();
        assert_eq!(knb_sents[0].len(), 9);
        assert_eq!(knb_sents[0][1], "携帯");
        let knb_trees = knb.parsed_sents(Some(&[first_fid.as_str()])).unwrap();
        assert_eq!(knb_trees.len(), 1);

        // 13. Auxiliary 5 datasets (swadesh, opinion_lexicon, sentence_polarity, subjectivity, qc).
        let swa = loaders::swadesh_with_finder(&finder).unwrap();
        assert!(!swa.entries(Some(&["en", "fr"])).unwrap().is_empty());

        let op = loaders::opinion_lexicon_with_finder(&finder).unwrap();
        assert_eq!(op.negative().unwrap()[0], "2-faced");

        let sp = loaders::sentence_polarity_with_finder(&finder).unwrap();
        assert_eq!(sp.categories(None).unwrap(), vec!["neg", "pos"]);

        let subj = loaders::subjectivity_with_finder(&finder).unwrap();
        assert_eq!(subj.categories(None).unwrap(), vec!["obj", "subj"]);

        let qc = loaders::qc_with_finder(&finder).unwrap();
        assert!(!qc.tuples(Some(&["test.txt"])).unwrap().is_empty());

        let tw = loaders::twitter_samples_with_finder(&finder).unwrap();
        let neg_strings = tw.strings(Some(&["negative_tweets.json"])).unwrap();
        assert_eq!(neg_strings.len(), 5000);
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
}
