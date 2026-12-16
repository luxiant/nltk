//! Full-stack layer 0-to-6 pipeline E2E tests and optional `http` loopback integration tests.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::Arc;

use nltk_resf::Tree;
use nltk_resf::chunk::{ChunkParserI, RegexpParser};
use nltk_resf::classify::{ClassifierI, FeatureValue, NaiveBayesClassifier};
use nltk_resf::corpus::reader::{CorpusRoot, FileIdSpec, PlaintextCorpusReader};
use nltk_resf::data::DataFinder;
use nltk_resf::downloader::{DownloadConfig, Downloader, InstallStatus, MemoryTransport};
use nltk_resf::grammar::FeatureGrammar;
use nltk_resf::inference::{
    CfgReadingCommand, DiscourseTester, Prover, ResolutionProver, TableauProver,
};
use nltk_resf::parse::{DependencyGraph, FeatureEarleyChartParser, FeatureParserI};
use nltk_resf::pathsec::SafeRoot;
use nltk_resf::probability::FreqDist;
use nltk_resf::sem::evaluate::{Assignment, Model, Valuation, read_valuation};
use nltk_resf::sem::logic::Expression;
use nltk_resf::sem::util::evaluate_sents_with_grammar;
use nltk_resf::stem::{PorterStemmer, StemmerI};
use nltk_resf::tag::{DefaultTagger, TaggerI, UnigramTagger};
use nltk_resf::tgrep::{tgrep_compile, tgrep_positions};
use nltk_resf::tokenize::{TokenizerI, TreebankWordTokenizer};
use nltk_resf::translate::Alignment;

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let offset = out.len() as u32;

        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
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
        central_dir.extend_from_slice(&offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    out.extend_from_slice(&central_dir);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn sha256_hex(data: &[u8]) -> String {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut state = INIT;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *slot =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    state.iter().map(|w| format!("{w:08x}")).collect()
}

// DD:DQ-155 — Exercise layers 0 through 6 in a single deterministic offline E2E pipeline.
#[test]
fn full_layer_0_to_6_pipeline_end_to_end() {
    // Layer 0 (nltk-infra): offline download -> SafeRoot install -> DataFinder.
    let dir = std::env::temp_dir().join(format!("nltk_full_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = SafeRoot::new(&dir).unwrap();

    let corpus_text = b"a dog walks\n";
    let zip_bytes = build_stored_zip(&[("mini/story.txt", corpus_text)]);
    let sha = sha256_hex(&zip_bytes);
    let idx_url = "https://example.org/nltk_data/index.xml";
    let pkg_url = "https://example.org/nltk_data/packages/corpora/mini.zip";
    let index_xml = format!(
        r#"<?xml version="1.0"?>
<nltk_data>
  <packages>
    <package id="mini" name="Mini E2E" subdir="corpora" size="{}" unzipped_size="{}" sha256_checksum="{sha}" unzip="1" url="{pkg_url}" />
  </packages>
  <collections />
</nltk_data>"#,
        zip_bytes.len(),
        corpus_text.len()
    );
    let transport = MemoryTransport::new()
        .with_entry(idx_url, index_xml.into_bytes())
        .with_entry(pkg_url, zip_bytes);
    let downloader = Downloader::new(transport, DownloadConfig::new().with_index_url(idx_url));
    let index = downloader.fetch_index().unwrap();
    assert_eq!(
        downloader.download(&index, "mini", &root, false).unwrap(),
        vec!["mini".to_owned()]
    );
    assert_eq!(
        downloader.status(&index, "mini", &root).unwrap(),
        InstallStatus::Installed
    );

    let finder = DataFinder::new(vec![dir.clone()]);
    let story_ptr = finder.find("corpora/mini/story.txt").unwrap();
    let loaded_raw = story_ptr.read_text(finder.archive_limits()).unwrap();
    assert_eq!(loaded_raw.trim(), "a dog walks");

    // Layer 3 (nltk-corpus): read installed corpus through PlaintextCorpusReader.
    let corpus_dir = dir.join("corpora/mini");
    let corpus_root = CorpusRoot::from_dir(&corpus_dir).unwrap();
    let reader = PlaintextCorpusReader::new(corpus_root, FileIdSpec::All).unwrap();
    let corpus_words = reader.words(None).unwrap();
    assert_eq!(corpus_words, vec!["a", "dog", "walks"]);

    // Layer 2 (nltk-text): tokenize, stem, and compute string distance.
    let tokens = TreebankWordTokenizer::new()
        .tokenize(loaded_raw.trim())
        .unwrap();
    assert_eq!(tokens, vec!["a", "dog", "walks"]);
    let stemmer = PorterStemmer::new();
    let stemmed = stemmer.stem("walks").unwrap();
    assert_eq!(stemmed, "walk");
    assert_eq!(nltk_resf::edit_distance(&stemmed, "walks").unwrap(), 1);

    // Layer 1 (nltk-core): frequency distribution + feature grammar + first-order logic.
    let fd = FreqDist::from_iter_checked(tokens.iter().cloned()).unwrap();
    assert_eq!(fd.n(), 3);
    let grammar = FeatureGrammar::from_string(
        r#"
% start S
S[SEM=<?subj(?vp)>] -> NP[SEM=?subj] VP[SEM=?vp]
NP[SEM=<?det(?n)>] -> Det[SEM=?det] N[SEM=?n]
Det[SEM=<\P Q. exists x.(P(x) & Q(x))>] -> 'a'
N[SEM=<\x. dog(x)>] -> 'dog'
VP[SEM=<\x. walk(x)>] -> 'walks'
"#,
    )
    .unwrap();

    // Layer 4 (nltk-nlp): POS tagger + NaiveBayes classifier.
    let default_tagger = Arc::new(DefaultTagger::new("NN"));
    let train_sents = vec![vec![
        ("a".to_owned(), Some("DT".to_owned())),
        ("dog".to_owned(), Some("NN".to_owned())),
        ("walks".to_owned(), Some("VBZ".to_owned())),
    ]];
    let tagger = UnigramTagger::train(&train_sents, Some(default_tagger), 0).unwrap();
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let tagged = tagger.tag(&token_refs).unwrap();
    let tagged_pairs: Vec<(String, String)> = tagged
        .into_iter()
        .map(|(w, t)| (w, t.unwrap_or_else(|| "NN".to_owned())))
        .collect();
    assert_eq!(
        tagged_pairs,
        vec![
            ("a".to_owned(), "DT".to_owned()),
            ("dog".to_owned(), "NN".to_owned()),
            ("walks".to_owned(), "VBZ".to_owned()),
        ]
    );

    let nb_train = vec![
        (
            BTreeMap::from([("word".to_owned(), FeatureValue::String("dog".to_owned()))]),
            "animal".to_owned(),
        ),
        (
            BTreeMap::from([("word".to_owned(), FeatureValue::String("car".to_owned()))]),
            "vehicle".to_owned(),
        ),
    ];
    let nb = NaiveBayesClassifier::train(&nb_train).unwrap();
    let label = nb
        .classify(&BTreeMap::from([(
            "word".to_owned(),
            FeatureValue::String("dog".to_owned()),
        )]))
        .unwrap();
    assert_eq!(label, "animal");

    // Layer 5 (nltk-parse): RegexpParser chunking + FeatureEarleyChartParser + TGrep.
    let chunker = RegexpParser::new("NP: {<DT><NN>}").unwrap();
    let chunk_tree = chunker.parse(&tagged_pairs).unwrap();
    assert_eq!(chunk_tree.label(), "S");

    let feat_parser = FeatureEarleyChartParser::new(grammar.clone());
    let feat_trees = feat_parser.parse(&token_refs).unwrap();
    assert_eq!(feat_trees.len(), 1);

    let sample_tree = Tree::from_string("(S (NP (DT a) (NN dog)) (VP (VBZ walks)))").unwrap();
    let tgrep_pat = tgrep_compile("NP < NN").unwrap();
    let positions = tgrep_positions(&tgrep_pat, &[sample_tree], true).unwrap();
    assert_eq!(positions.len(), 1);
    assert_eq!(positions[0].len(), 1);

    // Layer 6 (nltk-semantics): model-theoretic evaluation + theorem provers + DiscourseTester.
    let val: Valuation = read_valuation("dog => {d1}\nwalk => {d1}\n").unwrap();
    let domain: BTreeSet<String> = val.domain();
    let model = Model::new(domain, val).unwrap();
    let assignment = Assignment::empty(model.domain().clone());
    let eval_results = evaluate_sents_with_grammar(
        &[loaded_raw.trim()],
        grammar.clone(),
        &model,
        &assignment,
        "SEM",
    )
    .unwrap();
    assert_eq!(eval_results.len(), 1);
    assert_eq!(eval_results[0].len(), 1);
    assert_eq!(eval_results[0][0].2, nltk_resf::sem::EvalValue::Bool(true));

    let premise = Expression::from_string("exists x. (dog(x) & walk(x))").unwrap();
    let goal = Expression::from_string("exists x. dog(x)").unwrap();
    assert!(
        TableauProver::new()
            .prove(Some(&goal), std::slice::from_ref(&premise))
            .unwrap()
    );
    assert!(
        ResolutionProver::new()
            .prove(Some(&goal), &[premise])
            .unwrap()
    );

    let cmd = Arc::new(CfgReadingCommand::from_grammar(grammar));
    let mut dt = DiscourseTester::new(
        vec!["a dog walks".to_owned()],
        cmd,
        Arc::new(TableauProver::new()),
        None,
        Vec::new(),
    );
    let consistency = dt.check_consistency().unwrap();
    assert!(!consistency.is_empty());
    assert!(consistency.iter().all(|(_, ok)| *ok));

    let _ = fs::remove_dir_all(&dir);
}

// DD:F-1 — Confirm facade preserves DependencyGraph, sem::logic, and Issue #4044 metrics isolation.
// DD:DQ-154 — Audit top-level facade module separation with zero shadowing.
#[test]
fn top_level_facade_preserves_issue_4044_isolation_and_path_continuity() {
    let ref_tags = ["NN", "VB"];
    let test_tags = ["NN", "NN"];
    assert!((nltk_resf::metrics::accuracy(&ref_tags, &test_tags).unwrap() - 0.5).abs() < 1e-12);

    let reference = Alignment::from_pairs(vec![(0, 0), (1, 1)]);
    let hypothesis = Alignment::from_pairs(vec![(0, 0)]);
    let aer =
        nltk_resf::translate::metrics::alignment_error_rate(&reference, &hypothesis, None).unwrap();
    assert!(aer > 0.0 && aer < 1.0);

    let dg = DependencyGraph::from_conll("John\tNNP\t2\tSUBJ\nruns\tVBZ\t0\tROOT\n").unwrap();
    assert_eq!(dg.nodes().len(), 3);

    let expr = nltk_resf::sem::logic::Expression::from_string("all x. (P(x) -> P(x))").unwrap();
    assert_eq!(expr.to_string(), "all x.(P(x) -> P(x))");
}

// DD:DQ-154 — Verify top-level nltk::download_to against a local loopback server without external network.
// DD:DQ-155 — Verify normal install, checksum enforcement, size cap, and security rejections over loopback.
#[cfg(feature = "http")]
#[test]
fn loopback_nltk_download_to_e2e_verifies_install_checksum_and_security() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    use nltk_resf::NltkError;
    use nltk_resf::downloader::HttpTransportConfig;

    let payload = b"loopback punkt data";
    let zip_bytes = build_stored_zip(&[("loop_pkg/data.txt", payload)]);
    let good_sha = sha256_hex(&zip_bytes);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let index_xml = format!(
        r#"<?xml version="1.0"?>
<nltk_data>
  <packages>
    <package id="loop_pkg" name="Loopback Package" subdir="corpora" size="{}" unzipped_size="{}" sha256_checksum="{good_sha}" unzip="1" url="{base_url}/pkg.zip" />
    <package id="bad_pkg" name="Tampered Package" subdir="corpora" size="{}" unzipped_size="{}" sha256_checksum="0000000000000000000000000000000000000000000000000000000000000000" unzip="1" url="{base_url}/pkg.zip" />
  </packages>
  <collections>
    <collection id="bundle" name="Loopback Bundle">
      <item ref="loop_pkg" />
    </collection>
  </collections>
</nltk_data>"#,
        zip_bytes.len(),
        payload.len(),
        zip_bytes.len(),
        payload.len(),
    );

    let index_bytes = index_xml.into_bytes();
    let zip_for_server = zip_bytes.clone();
    let server = thread::spawn(move || {
        // Serve up to 7 sequential requests across all assertions.
        for _ in 0..7 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).is_err() {
                break;
            }
            let path = req_line.split_whitespace().nth(1).unwrap_or("/").to_owned();
            loop {
                let mut hdr = String::new();
                match reader.read_line(&mut hdr) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if hdr.trim().is_empty() => break,
                    Ok(_) => {}
                }
            }
            let (status, extra_hdr, body): (&str, &str, &[u8]) = match path.as_str() {
                "/index.xml" => ("200 OK", "", &index_bytes),
                "/pkg.zip" => ("200 OK", "", &zip_for_server),
                "/evil-redirect" => ("302 Found", "Location: file:///etc/passwd\r\n", b""),
                _ => ("404 Not Found", "", b""),
            };
            let header = format!(
                "HTTP/1.1 {status}\r\n{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
        }
    });

    let dir = std::env::temp_dir().join(format!("nltk_loopback_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = SafeRoot::new(&dir).unwrap();

    // 1. Default HTTPS-only config rejects plaintext http:// before touching the network.
    let https_only_cfg = DownloadConfig::new().with_index_url(format!("{base_url}/index.xml"));
    let https_only_err = nltk_resf::download_to(
        "loop_pkg",
        &root,
        &https_only_cfg,
        &HttpTransportConfig::default(),
        false,
    )
    .unwrap_err();
    assert!(matches!(https_only_err, NltkError::InvalidArgument { .. }));

    // 2. Normal install via collection over loopback succeeds and DataFinder loads the extracted file.
    let dl_cfg = DownloadConfig::new()
        .with_index_url(format!("{base_url}/index.xml"))
        .with_allow_insecure_http(true);
    let http_cfg = HttpTransportConfig::new().with_allow_http(true);

    let installed = nltk_resf::download_to("bundle", &root, &dl_cfg, &http_cfg, false).unwrap();
    assert_eq!(installed, vec!["loop_pkg".to_owned()]);

    let finder = DataFinder::new(vec![dir.clone()]);
    assert_eq!(
        finder.load_text("corpora/loop_pkg/data.txt").unwrap(),
        "loopback punkt data"
    );

    // 3. Re-invoking with force=false skips package re-download (only 1 index fetch).
    let skipped = nltk_resf::download_to("loop_pkg", &root, &dl_cfg, &http_cfg, false).unwrap();
    assert_eq!(skipped, vec!["loop_pkg".to_owned()]);

    // 4. Tampered checksum package is rejected with Domain error.
    let bad_err = nltk_resf::download_to("bad_pkg", &root, &dl_cfg, &http_cfg, true).unwrap_err();
    assert!(matches!(
        bad_err,
        NltkError::Domain {
            module: "downloader",
            ..
        }
    ));

    // 5. Response size cap smaller than index triggers Domain error.
    let tiny_cfg = dl_cfg.clone().with_max_download_bytes(16);
    let cap_err =
        nltk_resf::download_to("loop_pkg", &root, &tiny_cfg, &http_cfg, false).unwrap_err();
    assert!(matches!(
        cap_err,
        NltkError::Domain {
            module: "downloader",
            ..
        }
    ));

    // 6. Redirect to file:// scheme is refused cleanly.
    let evil_cfg = DownloadConfig::new()
        .with_index_url(format!("{base_url}/evil-redirect"))
        .with_allow_insecure_http(true);
    let evil_err =
        nltk_resf::download_to("loop_pkg", &root, &evil_cfg, &http_cfg, false).unwrap_err();
    assert!(matches!(
        evil_err,
        NltkError::Domain {
            module: "downloader",
            ..
        }
    ));

    server.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}
