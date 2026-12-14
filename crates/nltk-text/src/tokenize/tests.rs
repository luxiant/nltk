#[cfg(test)]
mod suite {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::error::{NltkError, SecurityErrorKind};
    use nltk_resf_infra::redos::RedosLimits;

    use super::super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "nltk_text_test_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn all_public_tokenizers_and_models_are_send_and_sync() {
        assert_send_sync::<TokenizeLimits>();
        assert_send_sync::<RegexpTokenizer>();
        assert_send_sync::<WhitespaceTokenizer>();
        assert_send_sync::<BlanklineTokenizer>();
        assert_send_sync::<WordPunctTokenizer>();
        assert_send_sync::<SpaceTokenizer>();
        assert_send_sync::<TabTokenizer>();
        assert_send_sync::<CharTokenizer>();
        assert_send_sync::<LineTokenizer>();
        assert_send_sync::<SExprTokenizer>();
        assert_send_sync::<TreebankWordTokenizer>();
        assert_send_sync::<TreebankWordDetokenizer>();
        assert_send_sync::<NLTKWordTokenizer>();
        assert_send_sync::<ToktokTokenizer>();
        assert_send_sync::<TweetTokenizer>();
        assert_send_sync::<TweetTokenizerConfig>();
        assert_send_sync::<MWETokenizer>();
        assert_send_sync::<SyllableTokenizer>();
        assert_send_sync::<LegalitySyllableTokenizer>();
        assert_send_sync::<PunktParameters>();
        assert_send_sync::<PunktLanguageVars>();
        assert_send_sync::<PunktTrainConfig>();
        assert_send_sync::<PunktTrainer>();
        assert_send_sync::<PunktSentenceTokenizer>();
        assert_send_sync::<PunktTabFiles>();
        assert_send_sync::<PunktDecoder>();
    }

    #[test]
    fn span_utilities_and_utf8_char_conversion() {
        let text = "안녕 🌍 hello!";
        let ws = WhitespaceTokenizer::new();
        let byte_spans = ws.span_tokenize(text).unwrap();
        let sliced: Vec<&str> = byte_spans.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(sliced, vec!["안녕", "🌍", "hello!"]);

        let char_spans = ws.span_tokenize_chars(text).unwrap();
        assert_eq!(char_spans, vec![(0, 2), (3, 4), (5, 11)]);

        // Reject mid-UTF-8 byte boundaries and out-of-range offsets.
        assert!(matches!(
            byte_spans_to_char_spans(text, &[(0, 1)]),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            byte_spans_to_char_spans(text, &[(0, text.len() + 1)]),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            byte_spans_to_char_spans(text, &[(5, 3)]),
            Err(NltkError::InvalidArgument { .. })
        ));

        // align_tokens doctest parity.
        assert_eq!(align_tokens(&["".to_owned()], "").unwrap(), vec![(0, 0)]);
        assert_eq!(
            align_tokens(&[], " ").unwrap(),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            align_tokens(&["ab".to_owned(), "cd".to_owned()], "ab cd ef").unwrap(),
            vec![(0, 2), (3, 5)]
        );
        assert!(matches!(
            align_tokens(&["ab".to_owned(), "efg".to_owned()], "ab cd ef"),
            Err(NltkError::InvalidArgument { .. })
        ));

        let s = "Good muffins cost $3.88\nin New York.  Please buy me\ntwo of them.\n\nThanks.";
        let ws_spans = ws.span_tokenize(s).unwrap();
        assert_eq!(
            ws_spans,
            vec![
                (0, 4),
                (5, 12),
                (13, 17),
                (18, 23),
                (24, 26),
                (27, 30),
                (31, 36),
                (38, 44),
                (45, 48),
                (49, 51),
                (52, 55),
                (56, 58),
                (59, 64),
                (66, 73),
            ]
        );
        assert_eq!(
            spans_to_relative(&ws_spans).unwrap(),
            vec![
                (0, 4),
                (1, 7),
                (1, 4),
                (1, 5),
                (1, 2),
                (1, 3),
                (1, 5),
                (2, 6),
                (1, 3),
                (1, 2),
                (1, 3),
                (1, 2),
                (1, 5),
                (2, 7),
            ]
        );
        assert_eq!(
            string_span_tokenize(s, " ").unwrap(),
            vec![
                (0, 4),
                (5, 12),
                (13, 17),
                (18, 26),
                (27, 30),
                (31, 36),
                (37, 37),
                (38, 44),
                (45, 48),
                (49, 55),
                (56, 58),
                (59, 73),
            ]
        );
        assert_eq!(regexp_span_tokenize(s, r"\s").unwrap(), ws_spans);
    }

    #[test]
    fn regexp_blankline_wordpunct_simple_and_sexpr_tokenizers() {
        let s = "Good muffins cost $3.88\nin New York.  Please buy me\ntwo of them.\n\nThanks.";

        assert_eq!(
            regexp_tokenize(s, r"\w+|\$[\d\.]+|\S+", false, true).unwrap(),
            vec![
                "Good", "muffins", "cost", "$3.88", "in", "New", "York", ".", "Please", "buy",
                "me", "two", "of", "them", ".", "Thanks", "."
            ]
        );
        assert_eq!(
            blankline_tokenize(s).unwrap(),
            vec![
                "Good muffins cost $3.88\nin New York.  Please buy me\ntwo of them.",
                "Thanks."
            ]
        );
        assert_eq!(
            blankline_tokenize("a b\n\nc d\n  \n\te").unwrap(),
            vec!["a b", "c d", "e"]
        );
        // Linear-time CWE-407 regression guard on long leading space run before single newline.
        let space_run = format!("{}\na", " ".repeat(100_000));
        assert_eq!(blankline_tokenize(&space_run).unwrap(), vec![space_run]);

        assert_eq!(
            wordpunct_tokenize(s).unwrap(),
            vec![
                "Good", "muffins", "cost", "$", "3", ".", "88", "in", "New", "York", ".", "Please",
                "buy", "me", "two", "of", "them", ".", "Thanks", "."
            ]
        );

        // RegexpTokenizer rejects backtracking lookahead syntax and enforces RedosLimits.
        assert!(matches!(
            RegexpTokenizer::new(r"(?=a)a"),
            Err(NltkError::Regex { .. })
        ));
        let tight = RedosLimits {
            max_input_len: 5,
            ..RedosLimits::default()
        };
        let rx = RegexpTokenizer::with_options(r"\w+", false, true, tight).unwrap();
        assert!(matches!(
            rx.tokenize("123456"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexInputTooLarge,
                ..
            })
        ));
        // Classic catastrophic ReDoS pattern finishes linearly without hanging.
        let evil = RegexpTokenizer::new(r"^(a+)+$").unwrap();
        let bait = format!("{}!", "a".repeat(2000));
        assert!(evil.tokenize(&bait).unwrap().is_empty());

        // Simple tokenizers.
        assert_eq!(
            TabTokenizer::new().tokenize("a\tb c\n\t d").unwrap(),
            vec!["a", "b c\n", " d"]
        );
        assert_eq!(
            CharTokenizer::new().tokenize("Hi🌍").unwrap(),
            vec!["H", "i", "🌍"]
        );
        assert_eq!(
            CharTokenizer::new().span_tokenize("Hi🌍").unwrap(),
            vec![(0, 1), (1, 2), (2, 6)]
        );
        assert_eq!(
            CharTokenizer::new().span_tokenize_chars("Hi🌍").unwrap(),
            vec![(0, 1), (1, 2), (2, 3)]
        );
        assert_eq!(
            line_tokenize(s, Blanklines::Keep).unwrap(),
            vec![
                "Good muffins cost $3.88",
                "in New York.  Please buy me",
                "two of them.",
                "",
                "Thanks."
            ]
        );
        assert_eq!(
            line_tokenize(s, Blanklines::Discard).unwrap(),
            vec![
                "Good muffins cost $3.88",
                "in New York.  Please buy me",
                "two of them.",
                "Thanks."
            ]
        );
        assert_eq!(
            line_tokenize("a\n\nb\n   \n", Blanklines::DiscardEof).unwrap(),
            vec!["a", "", "b"]
        );

        // SExprTokenizer parity and nesting-depth guard.
        assert_eq!(
            sexpr_tokenize("(a b (c d)) e f (g)").unwrap(),
            vec!["(a b (c d))", "e", "f", "(g)"]
        );
        assert!(matches!(
            SExprTokenizer::new().tokenize("c) d) e (f (g"),
            Err(NltkError::Domain {
                module: "tokenize",
                ..
            })
        ));
        assert_eq!(
            SExprTokenizer::new()
                .with_strict(false)
                .tokenize("c) d) e (f (g")
                .unwrap(),
            vec!["c", ")", "d", ")", "e", "(f (g"]
        );
        assert_eq!(
            SExprTokenizer::with_parens("<<", ">>")
                .unwrap()
                .tokenize("<<a <<b c>>>> d")
                .unwrap(),
            vec!["<<a <<b c>>>>", "d"]
        );
        let deep = format!("{}{}", "(".repeat(300), ")".repeat(300));
        assert!(matches!(
            SExprTokenizer::new().tokenize(&deep),
            Err(NltkError::Domain {
                module: "tokenize",
                ..
            })
        ));
    }

    #[test]
    fn treebank_nltk_word_tokenizer_and_detokenizer_golden_parity() {
        let tb = TreebankWordTokenizer::new();
        let nw = NLTKWordTokenizer::new();
        let detok = TreebankWordDetokenizer::new();

        // TreebankWordTokenizer doctests.
        let s0 = "Good muffins cost $3.88 (roughly 3,36 euros)\nin New York.  Please buy me\ntwo of them.\nThanks.";
        assert_eq!(
            tb.tokenize(s0).unwrap(),
            vec![
                "Good", "muffins", "cost", "$", "3.88", "(", "roughly", "3,36", "euros", ")", "in",
                "New", "York.", "Please", "buy", "me", "two", "of", "them.", "Thanks", "."
            ]
        );
        assert_eq!(
            tb.tokenize_with_options(s0, true).unwrap(),
            vec![
                "Good", "muffins", "cost", "$", "3.88", "-LRB-", "roughly", "3,36", "euros",
                "-RRB-", "in", "New", "York.", "Please", "buy", "me", "two", "of", "them.",
                "Thanks", "."
            ]
        );
        assert_eq!(
            tb.tokenize("They'll save and invest more.").unwrap(),
            vec!["They", "'ll", "save", "and", "invest", "more", "."]
        );
        assert_eq!(
            tb.tokenize("hi, my name can't hello,").unwrap(),
            vec!["hi", ",", "my", "name", "ca", "n't", "hello", ","]
        );

        // NLTKWordTokenizer golden cases from tokenize.doctest and test_tokenize.py.
        assert_eq!(
        nw.tokenize(
            "On a $50,000 mortgage of 30 years at 8 percent, the monthly payment would be $366.88."
        )
        .unwrap(),
        vec![
            "On", "a", "$", "50,000", "mortgage", "of", "30", "years", "at", "8", "percent", ",",
            "the", "monthly", "payment", "would", "be", "$", "366.88", "."
        ]
    );
        assert_eq!(
            nw.tokenize("\"We beat some pretty good teams to get here,\" Slocum said.")
                .unwrap(),
            vec![
                "``", "We", "beat", "some", "pretty", "good", "teams", "to", "get", "here", ",",
                "''", "Slocum", "said", "."
            ]
        );
        assert_eq!(
        nw.tokenize("Well, we couldn't have this predictable, cliche-ridden, \"Touched by an Angel\" (a show creator John Masius worked on) wanna-be if she didn't.")
            .unwrap(),
        vec![
            "Well", ",", "we", "could", "n't", "have", "this", "predictable", ",", "cliche-ridden",
            ",", "``", "Touched", "by", "an", "Angel", "''", "(", "a", "show", "creator", "John",
            "Masius", "worked", "on", ")", "wanna-be", "if", "she", "did", "n't", "."
        ]
    );
        assert_eq!(
            nw.tokenize("I cannot cannot work under these conditions!")
                .unwrap(),
            vec![
                "I",
                "can",
                "not",
                "can",
                "not",
                "work",
                "under",
                "these",
                "conditions",
                "!"
            ]
        );
        assert_eq!(
            nw.tokenize("It's more'n enough.").unwrap(),
            vec!["It", "'s", "more", "'n", "enough", "."]
        );
        assert_eq!(
            nw.tokenize("It's o'clock already").unwrap(),
            vec!["It", "'s", "o'clock", "already"]
        );
        assert_eq!(
            nw.tokenize("O'Connor went home").unwrap(),
            vec!["O'Connor", "went", "home"]
        );
        assert_eq!(
            nw.tokenize("'v' 're'").unwrap(),
            vec!["'", "v", "'", "'re", "'"]
        );
        assert_eq!(
            nw.tokenize("'Hard' to tell").unwrap(),
            vec!["'", "Hard", "'", "to", "tell"]
        );
        assert_eq!(
            nw.tokenize("\u{00AB}Now that I can do.\u{00BB}").unwrap(),
            vec!["\u{00AB}", "Now", "that", "I", "can", "do", ".", "\u{00BB}"]
        );
        assert_eq!(
            nw.tokenize("The food—which was delicious—reminded me of home.")
                .unwrap(),
            vec![
                "The",
                "food",
                "—",
                "which",
                "was",
                "delicious",
                "—",
                "reminded",
                "me",
                "of",
                "home",
                "."
            ]
        );
        assert_eq!(
            nw.tokenize("state-of-the-art").unwrap(),
            vec!["state-of-the-art"]
        );
        assert_eq!(
            nw.tokenize("This is a, *weird sentence with *asterisks in it.")
                .unwrap(),
            vec![
                "This",
                "is",
                "a",
                ",",
                "*",
                "weird",
                "sentence",
                "with",
                "*",
                "asterisks",
                "in",
                "it",
                "."
            ]
        );
        assert_eq!(
            nw.tokenize(
                "Why did dotdot.. not get tokenized but dotdotdot... did? How about manydots....."
            )
            .unwrap(),
            vec![
                "Why",
                "did",
                "dotdot",
                "..",
                "not",
                "get",
                "tokenized",
                "but",
                "dotdotdot",
                "...",
                "did",
                "?",
                "How",
                "about",
                "manydots",
                "....."
            ]
        );

        // Span alignment with double quotes & converted quotes.
        let quoted = "I said, \"I'd like to buy some ''good muffins\" which cost $3.88\n each in New (York).\"";
        let spans = nw.span_tokenize(quoted).unwrap();
        let expected_spans = vec![
            (0, 1),
            (2, 6),
            (6, 7),
            (8, 9),
            (9, 10),
            (10, 12),
            (13, 17),
            (18, 20),
            (21, 24),
            (25, 29),
            (30, 32),
            (32, 36),
            (37, 44),
            (44, 45),
            (46, 51),
            (52, 56),
            (57, 58),
            (58, 62),
            (64, 68),
            (69, 71),
            (72, 75),
            (76, 77),
            (77, 81),
            (81, 82),
            (82, 83),
            (83, 84),
        ];
        assert_eq!(spans, expected_spans);

        // Linear-time quote flood test (CWE-407).
        let flood = " \"q\" ".repeat(5_000);
        assert_eq!(nw.span_tokenize(&flood).unwrap().len(), 15_000);

        // Detokenizer parity including #3260 and #3210.
        let roundtrip_cases = [
            "On a $50,000 mortgage of 30 years at 8 percent, the monthly payment would be $366.88.",
            "\"We beat some pretty good teams to get here,\" Slocum said.",
            "I cannot cannot work under these conditions!",
            "The company spent 40.75% of its income last year.",
            "He arrived at 3:00 pm.",
            "There were 300,000, but that wasn't enough.",
            "How \"are\" you?",
            "<A sentence> with (many) [kinds] of {parentheses}. \"Sometimes it's inside (quotes)\". (\"Sometimes the otherway around\").",
        ];
        for case in roundtrip_cases {
            let toks = nw.tokenize(case).unwrap();
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            assert_eq!(detok.detokenize(&refs).unwrap(), case);
        }
        assert_eq!(
            detok
                .detokenize_with_options(&["-LRB-", "hello", "-RRB-"], true)
                .unwrap(),
            "(hello)"
        );
        assert_eq!(
            detok.detokenize(&["word", ",", "'", "''"]).unwrap(),
            "word,'\""
        );
        assert_eq!(
            detok
                .detokenize(&[
                    "I", "called", "Dr.", "Jones", ".", "I", "called", "Dr.", "Jones", "."
                ])
                .unwrap(),
            "I called Dr. Jones. I called Dr. Jones."
        );
        assert_eq!(
            detok.detokenize(&["wait", "...", "what"]).unwrap(),
            "wait...what"
        );
    }

    #[test]
    fn toktok_tokenizer_golden_parity() {
        let toktok = ToktokTokenizer::new();
        assert_eq!(
            toktok
                .tokenize_to_string("Is 9.5 or 525,600 my favorite number?")
                .unwrap(),
            "Is 9.5 or 525,600 my favorite number ?"
        );
        assert_eq!(
        toktok
            .tokenize_to_string(
                "The https://github.com/jonsafari/tok-tok/blob/master/tok-tok.pl is a website with/and/or slashes and sort of weird : things"
            )
            .unwrap(),
        "The https://github.com/jonsafari/tok-tok/blob/master/tok-tok.pl is a website with/and/or slashes and sort of weird : things"
    );
        assert_eq!(
        toktok
            .tokenize_to_string(
                "\u{00A1}This, is a sentence with weird\u{00BB} symbols\u{2026} appearing everywhere\u{00BF}"
            )
            .unwrap(),
        "\u{00A1} This , is a sentence with weird \u{00BB} symbols \u{2026} appearing everywhere \u{00BF}"
    );
        assert_eq!(
            toktok.tokenize_to_string("something ...").unwrap(),
            "something ..."
        );
        assert_eq!(
            toktok.tokenize_to_string("something.").unwrap(),
            "something ."
        );
        assert_eq!(
            toktok.tokenize_to_string("also more ... stuff.").unwrap(),
            "also more ... stuff ."
        );
        assert_eq!(
            toktok
                .tokenize_to_string("¿Quieres una taza de café?")
                .unwrap(),
            "¿ Quieres una taza de café ?"
        );
        assert_eq!(
            toktok.tokenize_to_string("«Sí, por favor.»").unwrap(),
            "« Sí , por favor . »"
        );
        assert_eq!(
            toktok.tokenize("a\t\tb").unwrap(),
            vec!["a", "&#9;", "&#9;", "b"]
        );
        // Transformed tab token cannot align back to raw source text.
        assert!(matches!(
            toktok.span_tokenize("a\tb"),
            Err(NltkError::Domain {
                module: "tokenize",
                ..
            })
        ));
    }

    #[test]
    fn tweet_tokenizer_golden_and_security_parity() {
        let t = TweetTokenizer::new();
        assert_eq!(
            t.tokenize("This is a cooool #dummysmiley: :-) :-P <3 and some arrows < > -> <--")
                .unwrap(),
            vec![
                "This",
                "is",
                "a",
                "cooool",
                "#dummysmiley",
                ":",
                ":-)",
                ":-P",
                "<3",
                "and",
                "some",
                "arrows",
                "<",
                ">",
                "->",
                "<--"
            ]
        );

        let t_strip_reduce = TweetTokenizer::new()
            .with_strip_handles(true)
            .with_reduce_len(true);
        assert_eq!(
            t_strip_reduce
                .tokenize("@remy: This is waaaaayyyy too much for you!!!!!!")
                .unwrap(),
            vec![
                ":", "This", "is", "waaayyy", "too", "much", "for", "you", "!", "!", "!"
            ]
        );
        assert_eq!(
            t_strip_reduce
                .tokenize("@mar_tin is a great developer. Contact him at mar_tin@email.com.")
                .unwrap(),
            vec![
                "is",
                "a",
                "great",
                "developer",
                ".",
                "Contact",
                "him",
                "at",
                "mar_tin@email.com",
                "."
            ]
        );
        assert_eq!(
            t_strip_reduce
                .tokenize("@myke: Let's test these words: resumé España München français")
                .unwrap(),
            vec![
                ":",
                "Let's",
                "test",
                "these",
                "words",
                ":",
                "resumé",
                "España",
                "München",
                "français"
            ]
        );

        // preserve_case=false lowercases words but keeps emoticons intact.
        let t_lower = TweetTokenizer::new().with_preserve_case(false);
        assert_eq!(
            t_lower
                .tokenize("@jrmy: I'm REALLY HAPPYYY about that! NICEEEE :D :P")
                .unwrap(),
            vec![
                "@jrmy", ":", "i'm", "really", "happyyy", "about", "that", "!", "niceeee", ":D",
                ":P"
            ]
        );

        // #3157: preserve non-Latin repeated runs when reduce_len=false, collapse punctuation hangs.
        assert_eq!(t.tokenize("Loooool").unwrap(), vec!["Loooool"]);
        assert_eq!(t.tokenize("Лооооол").unwrap(), vec!["Лооооол"]);
        assert_eq!(t.tokenize("!!!!!!!!").unwrap(), vec!["!", "!", "!"]);

        // #1954: ellipsis must not cross newlines.
        assert_eq!(
            t.tokenize("hello...\n...world").unwrap(),
            vec!["hello", "...", "...", "world"]
        );
        assert_eq!(t.tokenize("a.. .b").unwrap(), vec!["a", ".. .", "b"]);

        // Phone numbers option.
        assert_eq!(
            t.tokenize("My number is (393)  928 -3010, except it's not.")
                .unwrap(),
            vec![
                "My",
                "number",
                "is",
                "(393)  928 -3010",
                ",",
                "except",
                "it's",
                "not",
                "."
            ]
        );
        assert_eq!(
            TweetTokenizer::new()
                .with_match_phone_numbers(false)
                .tokenize("My number is 601-984-4813, except it's not.")
                .unwrap(),
            vec![
                "My", "number", "is", "601-984-", "4813", ",", "except", "it's", "not", "."
            ]
        );

        // Emoji ZWJ, skin tones, and flags (#3034, #3913).
        assert_eq!(t.tokenize("👨‍👩‍👧‍👧").unwrap(), vec!["👨‍👩‍👧‍👧"]);
        assert_eq!(t.tokenize("👨🏿").unwrap(), vec!["👨🏿"]);
        assert_eq!(
            t.tokenize("Hi 🇨🇦, 😍!!").unwrap(),
            vec!["Hi", "🇨🇦", ",", "😍", "!", "!"]
        );
        assert_eq!(t.tokenize("a\t\u{200D}b").unwrap(), vec!["a", "\u{200D}b"]);

        // HTML entity decoding (named, numeric, cp1252 0x80..=0x9F, illegal removal).
        assert_eq!(
            t.tokenize("Price: &pound;100 &#x80;50 &unknownentity; ok")
                .unwrap(),
            vec!["Price", ":", "£", "100", "€", "50", "ok"]
        );

        // Handle edge cases (max length 15, adjacent `@`).
        let t_strip = TweetTokenizer::new().with_strip_handles(true);
        assert_eq!(
            t_strip
                .tokenize("@abcdefghijklmnopqrstuvwxyz @abcdefghijklmno@abcde")
                .unwrap(),
            vec!["pqrstuvwxyz", "@abcdefghijklmno", "@abcde"]
        );

        // Untransformed text aligns spans; transformed text returns Domain error.
        let simple_tweet = "Hi @u :)";
        let spans = t.span_tokenize(simple_tweet).unwrap();
        let sliced: Vec<&str> = spans.iter().map(|&(s, e)| &simple_tweet[s..e]).collect();
        assert_eq!(sliced, vec!["Hi", "@u", ":)"]);
        assert!(matches!(
            t_lower.span_tokenize("HELLO"),
            Err(NltkError::Domain {
                module: "tokenize",
                ..
            })
        ));

        // ReDoS payloads finish linearly.
        for payload in ["a.".repeat(2000), "http://a(".repeat(2000)] {
            assert!(!t.tokenize(&payload).unwrap().is_empty());
        }
    }

    #[test]
    fn mwe_and_syllable_tokenizers_parity_and_guards() {
        let mut mwe = MWETokenizer::from_mwes([
            vec!["a", "little"],
            vec!["a", "little", "bit"],
            vec!["a", "lot"],
        ]);
        mwe.add_mwe(["in", "spite", "of"]);

        let input: Vec<&str> = "In a little or a little bit or a lot in spite of"
            .split_whitespace()
            .collect();
        assert_eq!(
            mwe.tokenize(&input).unwrap(),
            vec![
                "In",
                "a_little",
                "or",
                "a_little_bit",
                "or",
                "a_lot",
                "in_spite_of"
            ]
        );
        let partial: Vec<&str> = "This is a test in spite".split_whitespace().collect();
        assert_eq!(
            mwe.tokenize(&partial).unwrap(),
            vec!["This", "is", "a", "test", "in", "spite"]
        );

        let plus_mwe = MWETokenizer::from_mwes([["hors", "d'oeuvre"]]).with_separator("+");
        let meal: Vec<&str> = "An hors d'oeuvre tonight, sir?"
            .split_whitespace()
            .collect();
        assert_eq!(
            plus_mwe.tokenize(&meal).unwrap(),
            vec!["An", "hors+d'oeuvre", "tonight,", "sir?"]
        );

        // SyllableTokenizer parity & CWE-407 bounds.
        let ssp = SyllableTokenizer::new();
        assert_eq!(
            ssp.tokenize("justification").unwrap(),
            vec!["jus", "ti", "fi", "ca", "tion"]
        );
        assert_eq!(
            ssp.tokenize("foobar-like").unwrap(),
            vec!["foo", "bar", "-", "li", "ke"]
        );
        // <= 1 vowel bypasses max_token_len (matches test_syllable_tokenizer_numbers).
        let digits = "9".repeat(10_000);
        assert_eq!(ssp.tokenize(&digits).unwrap(), vec![digits]);
        // Multi-vowel oversized token is refused by DEFAULT_MAX_SYLLABLE_TOKEN_LEN (4096).
        let long_vowels = "a".repeat(5_000);
        assert!(matches!(
            ssp.tokenize(&long_vowels),
            Err(NltkError::InvalidArgument { .. })
        ));

        // LegalitySyllableTokenizer parity & CWE-407 bound.
        let lexicon = [
            "water", "win", "won", "wonder", "day", "do", "dog", "derby", "for", "fun", "full",
            "say", "see", "ten", "to", "cat", "cent", "this", "is", "a",
        ];
        let lp = LegalitySyllableTokenizer::new(&lexicon).unwrap();
        assert_eq!(lp.tokenize("wonderful").unwrap(), vec!["won", "der", "ful"]);
        assert!(matches!(
            lp.tokenize(&"a".repeat(5_000)),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn punkt_trainer_tokenizer_decoder_and_security_guards() {
        // Basic boundary realignment and leading-dot cases.
        let pst = PunktSentenceTokenizer::new();
        assert_eq!(
            pst.tokenize("See Section 3).  Or Section 2).  ").unwrap(),
            vec!["See Section 3).", "Or Section 2)."]
        );
        assert_eq!(
            pst.tokenize("See Section 3.)  Or Section 2.)  ").unwrap(),
            vec!["See Section 3.)", "Or Section 2.)"]
        );
        assert_eq!(
            pst.sentences_from_text("See Section 3.)  Or Section 2.)  ", false)
                .unwrap(),
            vec!["See Section 3.", ")  Or Section 2.", ")"]
        );
        assert_eq!(
            pst.tokenize(". This input starts with a dot. This used to cause issues.")
                .unwrap(),
            vec![
                ".",
                "This input starts with a dot.",
                "This used to cause issues."
            ]
        );

        // Custom PunktLanguageVars (Bengali danda `।`).
        let bengali_vars =
            PunktLanguageVars::new().with_sent_end_chars(vec!['.', '?', '!', '\u{0964}']);
        let bengali_pst = PunktSentenceTokenizer::new().with_lang_vars(bengali_vars);
        let bengali_text = "প্রথম বাক্য। দ্বিতীয় বাক্য।";
        assert_eq!(
            bengali_pst.tokenize(bengali_text).unwrap(),
            vec!["প্রথম বাক্য।", "দ্বিতীয় বাক্য।"]
        );

        // PunktTrainer determinism + PunktDecoder roundtrip.
        let corpus = "Dr. Smith went to Washington. Dr. Jones arrived later. Dr. Brown stayed home. Dr. Adams spoke clearly. He met Dr. Smith yesterday. She called Dr. Jones today. They thanked Dr. Brown warmly. We saw Dr. Adams outside.";
        let mut t1 = PunktTrainer::new();
        t1.train(corpus, true).unwrap();
        let p1 = t1.get_params();

        let mut t2 = PunktTrainer::new();
        t2.train(corpus, true).unwrap();
        let p2 = t2.get_params();
        assert_eq!(p1, p2);
        assert!(p1.abbrev_types.contains("dr"));

        let decoder = PunktDecoder::new();
        let encoded = decoder.encode(&p1).unwrap();
        let decoded = decoder.decode(&encoded).unwrap();
        assert_eq!(decoded, p1);

        // Empty files (like russian/collocations.tab and sent_starters.txt) decode cleanly.
        let empty_bundle = PunktTabFiles::default();
        assert_eq!(
            decoder.decode(&empty_bundle).unwrap(),
            PunktParameters::new()
        );

        // Malformed collocations or ortho_context are rejected.
        let bad_colloc = PunktTabFiles {
            collocations: "only_one_col\n".to_owned(),
            ..PunktTabFiles::default()
        };
        assert!(matches!(
            decoder.decode(&bad_colloc),
            Err(NltkError::Domain {
                module: "tokenize",
                ..
            })
        ));
        let bad_ortho = PunktTabFiles {
            ortho_context: "word\tnot_an_int\n".to_owned(),
            ..PunktTabFiles::default()
        };
        assert!(matches!(
            decoder.decode(&bad_ortho),
            Err(NltkError::Serialization { .. })
        ));
        assert!(matches!(
            PunktTabFiles::from_utf8_bytes(&[0xFF, 0xFE], b"", b"", b""),
            Err(NltkError::Serialization { .. })
        ));

        // Security validation of language names before DataFinder lookup.
        let temp_root = unique_temp_dir("punkt_sec");
        let eng_dir = temp_root
            .join("tokenizers")
            .join("punkt_tab")
            .join("english");
        fs::create_dir_all(&eng_dir).unwrap();
        fs::write(eng_dir.join("abbrev_types.txt"), "zzq\n").unwrap();
        fs::write(eng_dir.join("collocations.tab"), "").unwrap();
        fs::write(eng_dir.join("ortho_context.tab"), "").unwrap();
        fs::write(eng_dir.join("sent_starters.txt"), "").unwrap();

        let finder = DataFinder::new(vec![temp_root.clone()]);
        assert!(punkt_model_available_with_finder(&finder, "english").unwrap());
        assert!(!punkt_model_available_with_finder(&finder, "klingon").unwrap());
        assert_eq!(
            sent_tokenize_with_finder("I met zzq. Smith today. Then we left.", "english", &finder)
                .unwrap(),
            vec!["I met zzq. Smith today.", "Then we left."]
        );

        // Path traversal, control chars, combining marks, Windows devices, and oversized names.
        let security_rejected = [
            "../..",
            "english/../german",
            "/etc",
            "english/",
            "english\\german",
            "%2e%2e",
            "english\0",
            "english\n",
            "eng\u{200B}lish",
            "\u{202E}hsilgne",
            "englis\u{030C}h",
            "CON",
            "nul",
            "COM1",
            "LPT\u{00B3}",
            &"a".repeat(MAX_PUNKT_LANGUAGE_LEN + 1),
        ];
        for bad in security_rejected {
            assert!(
                matches!(
                    PunktSentenceTokenizer::load(&finder, bad),
                    Err(NltkError::SecurityViolation {
                        kind: SecurityErrorKind::PathTraversal,
                        ..
                    })
                ),
                "expected PathTraversal for {bad:?}"
            );
            assert!(
                matches!(
                    punkt_model_available_with_finder(&finder, bad),
                    Err(NltkError::SecurityViolation {
                        kind: SecurityErrorKind::PathTraversal,
                        ..
                    })
                ),
                "expected PathTraversal from punkt_model_available for {bad:?}"
            );
        }

        // InvalidArgument names.
        for bad in ["", " ", "english ", "en.v2", "nltk:english", "(a+)+$"] {
            assert!(
                matches!(
                    PunktSentenceTokenizer::load(&finder, bad),
                    Err(NltkError::InvalidArgument { .. })
                ),
                "expected InvalidArgument for {bad:?}"
            );
        }

        // preserve_line=true works without any punkt_tab model installed.
        let empty_finder = DataFinder::new(Vec::new());
        assert_eq!(
            word_tokenize_with_finder("I don't know.", "klingon", true, &empty_finder).unwrap(),
            vec!["I", "do", "n't", "know", "."]
        );
        assert_eq!(
            word_tokenize("I don't know.", "klingon", true).unwrap(),
            vec!["I", "do", "n't", "know", "."]
        );

        // Missing one of the four files makes punkt_model_available return Ok(false).
        fs::remove_file(eng_dir.join("sent_starters.txt")).unwrap();
        assert!(!punkt_model_available_with_finder(&finder, "english").unwrap());

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn real_upstream_punkt_tab_zip_compatibility_when_present() {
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
                let packages_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("..")
                    .join("..")
                    .join("..")
                    .join("nltk-original")
                    .join("nltk_data")
                    .join("packages");
                if !packages_dir.is_dir() {
                    return;
                }
                DataFinder::new(vec![packages_dir])
            }
        };
        if finder
            .find("tokenizers/punkt_tab/english/collocations.tab")
            .is_err()
        {
            return;
        }
        let languages = [
            "czech",
            "danish",
            "dutch",
            "english",
            "estonian",
            "finnish",
            "french",
            "german",
            "greek",
            "italian",
            "malayalam",
            "norwegian",
            "polish",
            "portuguese",
            "russian",
            "slovene",
            "spanish",
            "swedish",
            "turkish",
        ];
        for lang in languages {
            assert!(
                punkt_model_available_with_finder(&finder, lang).unwrap(),
                "expected {lang} to be available in real punkt_tab.zip"
            );
            let sents = sent_tokenize_with_finder("A b. C d.", lang, &finder).unwrap();
            assert!(!sents.is_empty(), "expected non-empty split for {lang}");
        }

        // Golden English & German parity cases from punkt.py and tokenize.doctest.
        let eng = PunktSentenceTokenizer::load(&finder, "english").unwrap();
        let para = "Punkt knows that the periods in Mr. Smith and Johann S. Bach\ndo not mark sentence boundaries.  And sometimes sentences\ncan start with non-capitalized words.  i is a good variable\nname.";
        assert_eq!(
            eng.tokenize(para).unwrap(),
            vec![
                "Punkt knows that the periods in Mr. Smith and Johann S. Bach\ndo not mark sentence boundaries.",
                "And sometimes sentences\ncan start with non-capitalized words.",
                "i is a good variable\nname.",
            ]
        );

        // Issue #2333 curly quotes and guillemets.
        assert_eq!(
            sent_tokenize_with("“First sentence.” Next one.", &eng).unwrap(),
            vec!["“First sentence.”", "Next one."]
        );
        assert_eq!(
            sent_tokenize_with("She asked, “Are you coming?” He nodded.", &eng).unwrap(),
            vec!["She asked, “Are you coming?”", "He nodded."]
        );
        assert_eq!(
            sent_tokenize_with("Il a dit «bonjour.» Puis il est parti.", &eng).unwrap(),
            vec!["Il a dit «bonjour.»", "Puis il est parti."]
        );

        // test_sent_tokenize golden cases.
        let cases: &[(&str, &[&str])] = &[
            (
                "this is a test. . new sentence.",
                &["this is a test.", ".", "new sentence."],
            ),
            ("This. . . That", &["This.", ".", ".", "That"]),
            ("This..... That", &["This..... That"]),
            ("This... That", &["This... That"]),
            ("This.. . That", &["This.. .", "That"]),
            ("This. .. That", &["This.", ".. That"]),
            ("This. ,. That", &["This.", ",.", "That"]),
            ("This!!! That", &["This!!!", "That"]),
            ("This! That", &["This!", "That"]),
            ("Hello.\tThere", &["Hello.", "There"]),
        ];
        for &(input, expected) in cases {
            assert_eq!(
                sent_tokenize_with(input, &eng).unwrap(),
                expected,
                "failed on {input:?}"
            );
        }

        // word_tokenize English vs German abbreviation handling.
        assert_eq!(
            word_tokenize_with("I called Dr. Jones. I called Dr. Jones.", &eng, false).unwrap(),
            vec![
                "I", "called", "Dr.", "Jones", ".", "I", "called", "Dr.", "Jones", "."
            ]
        );
        let german_text =
            "Ich muss unbedingt daran denken, Mehl, usw. fur einen Kuchen einzukaufen. Ich muss.";
        assert_eq!(
            word_tokenize_with_finder(german_text, "english", false, &finder).unwrap(),
            vec![
                "Ich",
                "muss",
                "unbedingt",
                "daran",
                "denken",
                ",",
                "Mehl",
                ",",
                "usw",
                ".",
                "fur",
                "einen",
                "Kuchen",
                "einzukaufen",
                ".",
                "Ich",
                "muss",
                "."
            ]
        );
        assert_eq!(
            word_tokenize_with_finder(german_text, "german", false, &finder).unwrap(),
            vec![
                "Ich",
                "muss",
                "unbedingt",
                "daran",
                "denken",
                ",",
                "Mehl",
                ",",
                "usw.",
                "fur",
                "einen",
                "Kuchen",
                "einzukaufen",
                ".",
                "Ich",
                "muss",
                "."
            ]
        );
    }
}
