use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use nltk::data::DataFinder;
use nltk::tokenize::{
    BlanklineTokenizer, Blanklines, CharTokenizer, LegalitySyllableTokenizer, LineTokenizer,
    MWETokenizer, PunktDecoder, PunktParameters, PunktTabFiles, PunktTrainer, SExprTokenizer,
    SpaceTokenizer, SyllableTokenizer, TabTokenizer, ToktokTokenizer, TreebankWordDetokenizer,
    align_tokens, byte_spans_to_char_spans, punkt_model_available_with_finder, sent_tokenize_with,
    sent_tokenize_with_finder, word_tokenize_with, word_tokenize_with_finder,
};
use nltk::{
    NLTKWordTokenizer, NltkError, PunktSentenceTokenizer, RegexpTokenizer, SecurityErrorKind,
    TokenizerI, TreebankWordTokenizer, TweetTokenizer, WhitespaceTokenizer, WordPunctTokenizer,
    word_tokenize,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "nltk_facade_text_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Build a minimal valid Stored (method 0) ZIP archive from `(name, bytes)` entries.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut archive = Vec::new();
    let mut central_dir = Vec::new();

    for &(name, data) in entries {
        let local_offset = archive.len() as u32;
        let name_bytes = name.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;

        // Local file header.
        archive.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        archive.extend_from_slice(&20u16.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes()); // stored
        archive.extend_from_slice(&0u16.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes());
        archive.extend_from_slice(&crc.to_le_bytes());
        archive.extend_from_slice(&size.to_le_bytes());
        archive.extend_from_slice(&size.to_le_bytes());
        archive.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes());
        archive.extend_from_slice(name_bytes);
        archive.extend_from_slice(data);

        // Central directory header.
        central_dir.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u32.to_le_bytes());
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = archive.len() as u32;
    let cd_size = central_dir.len() as u32;
    archive.extend_from_slice(&central_dir);

    // End of central directory record.
    archive.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());
    archive.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    archive.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    archive.extend_from_slice(&cd_size.to_le_bytes());
    archive.extend_from_slice(&cd_offset.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());

    archive
}

#[test]
fn facade_root_and_tokenize_module_expose_standard_tokenizers_and_spans() {
    let sample = "Good muffins cost $3.88\nin New York.  Please buy me\ntwo of them.\n\nThanks.";

    // Root convenience types.
    assert_eq!(
        WhitespaceTokenizer::new().tokenize(sample).unwrap().len(),
        14
    );
    assert_eq!(
        WordPunctTokenizer::new().tokenize(sample).unwrap().len(),
        20
    );
    assert_eq!(
        RegexpTokenizer::new(r"\w+|\$[\d\.]+|\S+")
            .unwrap()
            .tokenize(sample)
            .unwrap()
            .len(),
        17
    );
    assert_eq!(
        TreebankWordTokenizer::new()
            .tokenize("They'll save and invest more.")
            .unwrap(),
        vec!["They", "'ll", "save", "and", "invest", "more", "."]
    );
    assert_eq!(
        NLTKWordTokenizer::new()
            .tokenize("I cannot work under these conditions!")
            .unwrap(),
        vec![
            "I",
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
        TweetTokenizer::new().tokenize("Hi #NLTK :-) <3").unwrap(),
        vec!["Hi", "#NLTK", ":-)", "<3"]
    );

    // Submodule types & UTF-8 byte/char span roundtrip.
    let utf8_text = "서울 (Seoul) — 2026!";
    let nw = NLTKWordTokenizer::new();
    let byte_spans = nw.span_tokenize(utf8_text).unwrap();
    let sliced: Vec<&str> = byte_spans.iter().map(|&(s, e)| &utf8_text[s..e]).collect();
    assert_eq!(sliced, vec!["서울", "(", "Seoul", ")", "—", "2026", "!"]);

    let char_spans = byte_spans_to_char_spans(utf8_text, &byte_spans).unwrap();
    assert_eq!(char_spans, nw.span_tokenize_chars(utf8_text).unwrap());
    assert_eq!(char_spans[0], (0, 2));

    // Additional submodule tokenizers.
    assert_eq!(BlanklineTokenizer::new().tokenize(sample).unwrap().len(), 2);
    assert_eq!(
        LineTokenizer::new()
            .with_blanklines(Blanklines::Keep)
            .tokenize(sample)
            .unwrap()
            .len(),
        5
    );
    assert_eq!(
        SpaceTokenizer::new().tokenize("a b").unwrap(),
        vec!["a", "b"]
    );
    assert_eq!(
        TabTokenizer::new().tokenize("a\tb").unwrap(),
        vec!["a", "b"]
    );
    assert_eq!(
        CharTokenizer::new().tokenize("가A").unwrap(),
        vec!["가", "A"]
    );
    assert_eq!(
        SExprTokenizer::new().tokenize("(a (b c)) d").unwrap(),
        vec!["(a (b c))", "d"]
    );
    assert_eq!(
        ToktokTokenizer::new()
            .tokenize("Is 9.5 or 525,600 my favorite number?")
            .unwrap(),
        vec![
            "Is", "9.5", "or", "525,600", "my", "favorite", "number", "?"
        ]
    );
    assert_eq!(
        TreebankWordDetokenizer::new()
            .detokenize(&["I", "do", "n't", "know", "."])
            .unwrap(),
        "I don't know."
    );
    assert_eq!(
        MWETokenizer::from_mwes([["New", "York"]])
            .tokenize(&["in", "New", "York", "now"])
            .unwrap(),
        vec!["in", "New_York", "now"]
    );
    assert_eq!(
        SyllableTokenizer::new().tokenize("justification").unwrap(),
        vec!["jus", "ti", "fi", "ca", "tion"]
    );
    let lp = LegalitySyllableTokenizer::new(&["won", "der", "ful", "water", "day", "for"]).unwrap();
    assert_eq!(lp.tokenize("wonderful").unwrap(), vec!["won", "der", "ful"]);
    assert_eq!(
        align_tokens(&["New".to_owned(), "York".to_owned()], "in New York").unwrap(),
        vec![(3, 6), (7, 11)]
    );

    // Top-level word_tokenize with preserve_line=true works without punkt_tab data.
    assert_eq!(
        word_tokenize("It's working!", "english", true).unwrap(),
        vec!["It", "'s", "working", "!"]
    );
}

#[test]
fn facade_e2e_punkt_tab_zip_loader_and_three_tier_sent_word_tokenize() {
    let temp_root = unique_temp_dir("punkt_zip");
    let tokenizers_dir = temp_root.join("tokenizers");
    fs::create_dir_all(&tokenizers_dir).unwrap();

    // Build a synthetic punkt_tab.zip using PunktDecoder::encode.
    let mut params = PunktParameters::new();
    params.abbrev_types.insert("dr".to_owned());
    params.abbrev_types.insert("mr".to_owned());
    params.sent_starters.insert("then".to_owned());
    let bundle: PunktTabFiles = PunktDecoder::new().encode(&params).unwrap();

    let zip_bytes = build_stored_zip(&[
        (
            "punkt_tab/english/abbrev_types.txt",
            bundle.abbrev_types.as_bytes(),
        ),
        (
            "punkt_tab/english/sent_starters.txt",
            bundle.sent_starters.as_bytes(),
        ),
        (
            "punkt_tab/english/collocations.tab",
            bundle.collocations.as_bytes(),
        ),
        (
            "punkt_tab/english/ortho_context.tab",
            bundle.ortho_context.as_bytes(),
        ),
    ]);
    fs::write(tokenizers_dir.join("punkt_tab.zip"), zip_bytes).unwrap();

    let finder = DataFinder::new(vec![temp_root.clone()]);
    assert!(punkt_model_available_with_finder(&finder, "english").unwrap());
    assert!(!punkt_model_available_with_finder(&finder, "french").unwrap());

    // Tier 1 & Tier 2 sent_tokenize / word_tokenize.
    let punkt = PunktSentenceTokenizer::load(&finder, "english").unwrap();
    let text = "Dr. Jones met Mr. Smith. Then they left.";
    let sents_t1 = sent_tokenize_with(text, &punkt).unwrap();
    let sents_t2 = sent_tokenize_with_finder(text, "english", &finder).unwrap();
    assert_eq!(
        sents_t1,
        vec!["Dr. Jones met Mr. Smith.", "Then they left."]
    );
    assert_eq!(sents_t1, sents_t2);

    let words_t1 = word_tokenize_with(text, &punkt, false).unwrap();
    let words_t2 = word_tokenize_with_finder(text, "english", false, &finder).unwrap();
    assert_eq!(
        words_t1,
        vec![
            "Dr.", "Jones", "met", "Mr.", "Smith", ".", "Then", "they", "left", "."
        ]
    );
    assert_eq!(words_t1, words_t2);

    // Ensure unsafe pickle request and traversal language are blocked at the facade boundary.
    assert!(matches!(
        finder.load_bytes("tokenizers/punkt/english.pickle"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::UnsafeDeserialization,
            ..
        })
    ));
    assert!(matches!(
        PunktSentenceTokenizer::load(&finder, "../english"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::PathTraversal,
            ..
        })
    ));

    // Train a fresh Punkt model via facade PunktTrainer and verify deterministic splits.
    let mut trainer = PunktTrainer::new();
    trainer
        .train(
            "Dr. Kim taught Rust in class today. Dr. Lee taught NLP in the lab yesterday. Dr. Park taught math at the university. He met Dr. Kim before lunch. She asked Dr. Lee about corpora. They thanked Dr. Park after class.",
            true,
        )
        .unwrap();
    let trained = PunktSentenceTokenizer::from_parameters(trainer.get_params());
    assert_eq!(
        trained
            .tokenize("Dr. Kim arrived. Then we started.")
            .unwrap(),
        vec!["Dr. Kim arrived.", "Then we started."]
    );

    let _ = fs::remove_dir_all(&temp_root);
}
