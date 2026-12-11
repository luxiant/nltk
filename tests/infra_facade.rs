//! Integration tests verifying the top-level `nltk` facade surface and security boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use nltk::collections::{
    LazyConcatenation, LazyEnumerate, LazyMap, LazySequence, LazySubsequence, LazyZip, OrderedMap,
};
use nltk::pathsec::{SafeRoot, validate_archive_member_path};
use nltk::redos::{
    BoundedRegex, DEFAULT_COMPILED_SIZE_LIMIT, DEFAULT_DFA_SIZE_LIMIT, DEFAULT_MAX_INPUT_LEN,
    DEFAULT_MAX_PATTERN_LEN, RedosLimits,
};
use nltk::util::{
    MAX_EVERYGRAMS_DEFAULT_LEN, MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW, PadOptions,
    bigrams_with_options, breadth_first, choose, flatten, invert_dict, invert_graph,
    ngrams_with_options, pad_sequence_with, transitive_closure, trigrams_with_options, unique_list,
};
use nltk::{NltkError, SecurityErrorKind};

// DD:DQ-14 — Verify top-level convenience function re-exports on the nltk crate root.
#[test]
fn top_level_facade_convenience_functions_work() {
    assert_eq!(
        nltk::bigrams(["the", "quick", "fox"]).collect::<Vec<_>>(),
        vec![("the", "quick"), ("quick", "fox")]
    );
    assert_eq!(
        nltk::trigrams([1, 2, 3, 4]).collect::<Vec<_>>(),
        vec![(1, 2, 3), (2, 3, 4)]
    );
    assert_eq!(
        nltk::ngrams([1, 2, 3, 4], 2).unwrap().collect::<Vec<_>>(),
        vec![vec![1, 2], vec![2, 3], vec![3, 4]]
    );
    assert_eq!(
        nltk::everygrams(["a", "b", "c"], 1, Some(2))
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
        nltk::skipgrams(["a", "b", "c", "d"], 2, 1)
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
        nltk::pad_sequence(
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
        nltk::pairwise([10, 20, 30]).collect::<Vec<_>>(),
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
        nltk::ngrams([1, 2], 0),
        Err(NltkError::InvalidArgument { .. })
    ));
}
