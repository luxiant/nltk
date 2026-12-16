//! Integration tests verifying the top-level `nltk` facade surface and security boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use nltk_resf::collections::{
    LazyConcatenation, LazyEnumerate, LazyMap, LazySequence, LazySubsequence, LazyZip, OrderedMap,
};
use nltk_resf::data::{
    ArchiveLimits, DEFAULT_MAX_ARCHIVE_ENTRIES, DEFAULT_MAX_ARCHIVE_ENTRY_BYTES,
    DEFAULT_MAX_ARCHIVE_TOTAL_BYTES, DEFAULT_MAX_COMPRESSION_RATIO, DataFinder,
    MAX_ZIP_FALLBACK_DEPTH, PathPointer, ResourceDecoder, ResourceFormat,
};
use nltk_resf::downloader::{
    DEFAULT_INDEX_URL, DEFAULT_MAX_DOWNLOAD_BYTES, DownloadConfig, Downloader, InstallStatus,
    MemoryTransport, OfflineTransport, parse_index_xml,
};
use nltk_resf::jsontags::{
    DEFAULT_MAX_JSON_DEPTH, JsonTagCodec, JsonTagRegistry, JsonValue, TAG_PREFIX,
};
use nltk_resf::pathsec::{SafeRoot, validate_archive_member_path};
use nltk_resf::redos::{
    BoundedRegex, DEFAULT_COMPILED_SIZE_LIMIT, DEFAULT_DFA_SIZE_LIMIT, DEFAULT_MAX_INPUT_LEN,
    DEFAULT_MAX_PATTERN_LEN, RedosLimits,
};
use nltk_resf::tabdata::{
    decode_int_map, decode_lines, decode_row, decode_string_map, decode_string_set, decode_table,
    encode_int_map, encode_lines, encode_row, encode_string_map, encode_string_set, encode_table,
};
use nltk_resf::util::{
    MAX_EVERYGRAMS_DEFAULT_LEN, MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW, PadOptions,
    bigrams_with_options, breadth_first, choose, flatten, invert_dict, invert_graph,
    ngrams_with_options, pad_sequence_with, transitive_closure, trigrams_with_options, unique_list,
};
use nltk_resf::{NltkError, Result, SecurityErrorKind};

// DD:DQ-14 — Verify top-level convenience function re-exports on the nltk crate root.
#[test]
fn top_level_facade_convenience_functions_work() {
    assert_eq!(
        nltk_resf::bigrams(["the", "quick", "fox"]).collect::<Vec<_>>(),
        vec![("the", "quick"), ("quick", "fox")]
    );
    assert_eq!(
        nltk_resf::trigrams([1, 2, 3, 4]).collect::<Vec<_>>(),
        vec![(1, 2, 3), (2, 3, 4)]
    );
    assert_eq!(
        nltk_resf::ngrams([1, 2, 3, 4], 2)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![vec![1, 2], vec![2, 3], vec![3, 4]]
    );
    assert_eq!(
        nltk_resf::everygrams(["a", "b", "c"], 1, Some(2))
            .unwrap()
            .collect::<Vec<_>>(),
        vec![
            vec!["a"],
            vec!["a", "b"],
            vec!["b"],
            vec!["b", "c"],
            vec!["c"],
        ]
    );
    assert_eq!(
        nltk_resf::skipgrams(["a", "b", "c", "d"], 2, 1)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![
            vec!["a", "b"],
            vec!["a", "c"],
            vec!["b", "c"],
            vec!["b", "d"],
            vec!["c", "d"],
        ]
    );
    assert_eq!(
        nltk_resf::pad_sequence(
            ["hi"],
            2,
            PadOptions::new()
                .with_pad_left(true)
                .with_pad_right(true)
                .with_left_symbol("<s>")
                .with_right_symbol("</s>"),
        )
        .unwrap()
        .collect::<Vec<_>>(),
        vec![Some("<s>"), Some("hi"), Some("</s>")]
    );
    assert_eq!(
        nltk_resf::pairwise([10, 20, 30]).collect::<Vec<_>>(),
        vec![(10, 20), (20, 30)]
    );
}

#[test]
fn facade_collections_and_util_submodules_expose_full_infra1_surface() {
    let sub = LazySubsequence::new(vec![1, 2, 3, 4], 1, 3);
    let concat = LazyConcatenation::new(vec![sub, LazySubsequence::new(vec![5, 6], 0, 2)]);
    let mapped = LazyMap::new(concat, |x| x * 2);
    let zipped = LazyZip::new(mapped, vec!["a", "b", "c", "d"]);
    let enumerated = LazyEnumerate::new(zipped);
    assert_eq!(
        enumerated.iter().collect::<Vec<_>>(),
        vec![(0, (4, "a")), (1, (6, "b")), (2, (10, "c")), (3, (12, "d"))]
    );

    let mut ordered = OrderedMap::new();
    ordered.insert("z", 1);
    ordered.insert("a", 2);
    assert_eq!(ordered.keys().copied().collect::<Vec<_>>(), vec!["z", "a"]);

    assert_eq!(MAX_EVERYGRAMS_DEFAULT_LEN, 256);
    assert_eq!(MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW, 1_000_000);
    assert_eq!(choose(6, 2).unwrap(), 15);
    assert_eq!(
        pad_sequence_with(["x"], 2, Some("<L>"), Some("<R>"))
            .unwrap()
            .collect::<Vec<_>>(),
        vec!["<L>", "x", "<R>"]
    );
    assert_eq!(
        ngrams_with_options(["x"], 2, PadOptions::new().with_pad_left(true))
            .unwrap()
            .collect::<Vec<_>>(),
        vec![vec![None, Some("x")]]
    );
    assert_eq!(
        bigrams_with_options(["x"], PadOptions::new().with_pad_right(true)).collect::<Vec<_>>(),
        vec![(Some("x"), None)]
    );
    assert_eq!(
        trigrams_with_options(
            ["x"],
            PadOptions::new()
                .with_pad_left(true)
                .with_left_symbol("<s>")
        )
        .collect::<Vec<_>>(),
        vec![(Some("<s>"), Some("<s>"), Some("x"))]
    );
    assert_eq!(breadth_first(1, |_| Vec::<i32>::new(), Some(0)), vec![1]);
    assert_eq!(
        transitive_closure(&BTreeMap::from([(1, BTreeSet::from([2]))]), false)[&1],
        BTreeSet::from([2])
    );
    assert_eq!(
        invert_dict(&BTreeMap::from([("k", vec!["v"])]))["v"],
        vec!["k"]
    );
    assert_eq!(
        invert_graph(&BTreeMap::from([("u", BTreeSet::from(["v"]))]))["v"],
        BTreeSet::from(["u"])
    );
    assert_eq!(flatten(vec![vec![1], vec![2, 3]]), vec![1, 2, 3]);
    assert_eq!(unique_list([3, 1, 3, 2]), vec![3, 1, 2]);
}

#[test]
fn facade_pathsec_redos_and_error_scenarios() {
    let dir = std::env::temp_dir().join(format!("nltk_facade_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let root = SafeRoot::new(&dir).unwrap();
    let ok_path = root.resolve("data/sample.txt").unwrap();
    assert!(ok_path.as_path().starts_with(root.as_path()));

    let traversal_err = root.resolve("../outside.txt").unwrap_err();
    assert!(matches!(
        traversal_err,
        NltkError::SecurityViolation {
            kind: SecurityErrorKind::PathTraversal,
            ..
        }
    ));

    let _ = fs::remove_dir_all(&dir);

    assert_eq!(
        validate_archive_member_path("tokenizers/punkt_tab/english/collocations.tab").unwrap(),
        PathBuf::from("tokenizers/punkt_tab/english/collocations.tab")
    );
    assert!(matches!(
        validate_archive_member_path("sub/CON.txt"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::InvalidArchiveEntry,
            ..
        })
    ));

    let defaults = RedosLimits::default();
    assert_eq!(defaults.max_pattern_len, DEFAULT_MAX_PATTERN_LEN);
    assert_eq!(defaults.max_input_len, DEFAULT_MAX_INPUT_LEN);
    assert_eq!(defaults.compiled_size_limit, DEFAULT_COMPILED_SIZE_LIMIT);
    assert_eq!(defaults.dfa_size_limit, DEFAULT_DFA_SIZE_LIMIT);

    let rx = BoundedRegex::new(
        r"[a-z]+",
        RedosLimits {
            max_input_len: 4,
            ..defaults
        },
    )
    .unwrap();
    assert_eq!(rx.find("abc").unwrap(), Some((0, 3)));
    assert!(matches!(
        rx.is_match("abcde"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::RegexInputTooLarge,
            ..
        })
    ));
    assert!(matches!(
        nltk_resf::ngrams([1, 2], 0),
        Err(NltkError::InvalidArgument { .. })
    ));
}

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

        // Local file header (method 0 = stored).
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

        // Central directory header.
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

    // End of central directory record.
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

fn sha256_hex_for_test(data: &[u8]) -> String {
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

struct LexiconTagCodec;

impl JsonTagCodec for LexiconTagCodec {
    fn tag(&self) -> &str {
        "Lexicon"
    }

    fn decode_value(&self, payload: &JsonValue) -> Result<JsonValue> {
        Ok(payload.clone())
    }

    fn encode_value(&self, payload: &JsonValue) -> Result<JsonValue> {
        Ok(payload.clone())
    }
}

struct TaggedJsonDecoder {
    registry: JsonTagRegistry,
}

impl ResourceDecoder for TaggedJsonDecoder {
    type Output = JsonValue;

    fn decode(&self, bytes: &[u8], _resource_name: &str) -> Result<Self::Output> {
        let text = std::str::from_utf8(bytes)
            .map_err(|err| NltkError::serialization("utf-8", err.to_string()))?;
        self.registry.decode_str(text)
    }
}

// DD:DQ-25 — Verify second-phase facade modules (jsontags, tabdata, data, downloader) end-to-end.
#[test]
fn facade_infra2_serialization_and_security_surface() {
    assert_eq!(DEFAULT_MAX_JSON_DEPTH, 128);
    assert_eq!(TAG_PREFIX, '!');
    assert_eq!(MAX_ZIP_FALLBACK_DEPTH, 8);
    assert_eq!(
        DEFAULT_INDEX_URL,
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml"
    );
    assert_eq!(DEFAULT_MAX_DOWNLOAD_BYTES, 128 * 1024 * 1024);
    assert_eq!(
        ArchiveLimits::default().max_entries,
        DEFAULT_MAX_ARCHIVE_ENTRIES
    );
    assert_eq!(
        ArchiveLimits::default().max_entry_bytes,
        DEFAULT_MAX_ARCHIVE_ENTRY_BYTES
    );
    assert_eq!(
        ArchiveLimits::default().max_total_bytes,
        DEFAULT_MAX_ARCHIVE_TOTAL_BYTES
    );
    assert_eq!(
        ArchiveLimits::default().max_compression_ratio,
        DEFAULT_MAX_COMPRESSION_RATIO
    );

    // tabdata roundtrips across all exported helpers.
    assert_eq!(encode_row(&["a", "b"]).unwrap(), "a\tb");
    assert_eq!(decode_row("a\tb\n").unwrap(), vec!["a", "b"]);
    assert_eq!(encode_table(&[vec!["1", "2"]]).unwrap(), "1\t2");
    assert_eq!(decode_table("1\t2\r\n").unwrap(), vec![vec!["1", "2"]]);
    assert_eq!(
        decode_lines(&encode_lines(&["x", "y"]).unwrap()).unwrap(),
        vec!["x", "y"]
    );

    let set = BTreeSet::from(["b".to_owned(), "a".to_owned()]);
    assert_eq!(
        decode_string_set(&encode_string_set(&set).unwrap()).unwrap(),
        set
    );

    let smap = BTreeMap::from([("k".to_owned(), "v".to_owned())]);
    assert_eq!(
        decode_string_map(&encode_string_map(&smap).unwrap()).unwrap(),
        smap
    );

    let imap = BTreeMap::from([("tok".to_owned(), 7)]);
    assert_eq!(
        decode_int_map(&encode_int_map(&imap).unwrap()).unwrap(),
        imap
    );

    // OfflineTransport reports explicit offline domain error after O-3 consumption.
    let offline = Downloader::new(OfflineTransport, DownloadConfig::default());
    assert!(matches!(
        offline.fetch_index(),
        Err(NltkError::Domain {
            module: "downloader",
            ..
        })
    ));

    // SecurityErrorKind::UnsafeXml and UnsafeDeserialization through facade.
    assert!(matches!(
        parse_index_xml("<!DOCTYPE x><nltk_data/>"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::UnsafeXml,
            ..
        })
    ));
    assert!(matches!(
        ResourceFormat::from_resource_name("tokenizers/punkt/english.pickle"),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::UnsafeDeserialization,
            ..
        })
    ));
}

// DD:DQ-25 — Run full infra arc E2E: MemoryTransport -> SafeRoot install -> DataFinder -> decoders.
#[test]
fn facade_end_to_end_offline_download_and_data_loading() {
    let dir = std::env::temp_dir().join(format!("nltk_facade_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = SafeRoot::new(&dir).unwrap();

    let mut registry = JsonTagRegistry::new();
    registry.register(Arc::new(LexiconTagCodec)).unwrap();

    let model_payload = JsonValue::Object(BTreeMap::from([
        ("version".to_owned(), JsonValue::Int(1)),
        ("lang".to_owned(), JsonValue::String("en".to_owned())),
    ]));
    let tagged_json = registry.encode_tagged("Lexicon", &model_payload).unwrap();
    let counts_tab = encode_int_map(&BTreeMap::from([
        ("apple".to_owned(), 10),
        ("banana".to_owned(), 3),
    ]))
    .unwrap();

    let zip_bytes = build_stored_zip(&[
        ("mini_pkg/model.jsontags", tagged_json.as_bytes()),
        ("mini_pkg/counts.tab", counts_tab.as_bytes()),
    ]);
    let unzipped_size = tagged_json.len() + counts_tab.len();
    let sha256 = sha256_hex_for_test(&zip_bytes);

    let index_url = "https://example.org/nltk_data/index.xml";
    let pkg_url = "https://example.org/nltk_data/packages/models/mini_pkg.zip";
    let index_xml = format!(
        r#"<?xml version="1.0"?>
<?xml-stylesheet href="index.xsl" type="text/xsl"?>
<nltk_data>
  <packages>
    <package id="mini_pkg" name="Mini Package" subdir="models" size="{}" unzipped_size="{unzipped_size}" sha256_checksum="{sha256}" unzip="1" url="{pkg_url}" />
  </packages>
  <collections>
    <collection id="core" name="Core test bundle">
      <item ref="mini_pkg" />
    </collection>
  </collections>
</nltk_data>"#,
        zip_bytes.len()
    );

    let transport = MemoryTransport::new()
        .with_entry(index_url, index_xml.into_bytes())
        .with_entry(pkg_url, zip_bytes);
    let downloader = Downloader::new(transport, DownloadConfig::new().with_index_url(index_url));

    let index = downloader.fetch_index().unwrap();
    assert_eq!(
        downloader.status(&index, "mini_pkg", &root).unwrap(),
        InstallStatus::NotInstalled
    );

    let installed = downloader
        .download_collection(&index, "core", &root)
        .unwrap();
    assert_eq!(installed, vec!["mini_pkg".to_owned()]);
    assert_eq!(
        downloader.status(&index, "mini_pkg", &root).unwrap(),
        InstallStatus::Installed
    );

    let finder = DataFinder::new(vec![dir.clone()]);
    let ptr = finder.find("models/mini_pkg/counts.tab").unwrap();
    assert!(matches!(ptr, PathPointer::FileSystem(_)));

    let loaded_counts =
        decode_int_map(&finder.load_text("models/mini_pkg/counts.tab").unwrap()).unwrap();
    assert_eq!(loaded_counts.get("apple"), Some(&10));
    assert_eq!(loaded_counts.get("banana"), Some(&3));

    let decoder = TaggedJsonDecoder { registry };
    let loaded_model = finder
        .load_with("models/mini_pkg/model.jsontags", &decoder)
        .unwrap();
    assert_eq!(loaded_model, model_payload);

    // Removing the extracted directory exercises automatic `.zip` fallback loading through DataFinder.
    fs::remove_dir_all(dir.join("models/mini_pkg")).unwrap();
    let zip_ptr = finder.find("models/mini_pkg/counts.tab").unwrap();
    assert!(matches!(zip_ptr, PathPointer::Zip(_)));
    let from_zip =
        decode_int_map(&finder.load_text("models/mini_pkg/counts.tab").unwrap()).unwrap();
    assert_eq!(from_zip, loaded_counts);

    let _ = fs::remove_dir_all(&dir);
}
