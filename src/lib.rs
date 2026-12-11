//! Top-level facade crate for the Natural Language Toolkit in Rust.
//!
//! All re-exports are declared explicitly to prevent namespace shadowing while preserving
//! ergonomic NLTK top-level access.

// DD:F-3 — Deny unsafe code across the top-level facade crate.
#![deny(unsafe_code)]

// DD:DQ-2 — Depend unidirectionally on layer-0 nltk-infra.
// DD:DQ-14 — Explicitly re-export unified error types at the crate root.
pub use nltk_infra::{NltkError, Result, SecurityErrorKind};

// DD:F-1 — Preserve ergonomic top-level NLTK convenience functions without wildcard imports.
// DD:DQ-14 — Explicitly re-export primary sequence and n-gram helpers at the crate root.
// DD:rej:wildcard-reexport — Avoid pub use ...::*; to eliminate namespace shadowing.
pub use nltk_infra::util::{
    bigrams, everygrams, ngrams, pad_sequence, pairwise, skipgrams, trigrams,
};

/// Lazy sequence combinators and deterministic insertion-ordered map.
pub mod collections {
    // DD:DQ-14 — Explicitly re-export layer-0 collection types.
    pub use nltk_infra::collections::{
        LazyConcatenation, LazyEnumerate, LazyMap, LazySequence, LazySequenceIter, LazySubsequence,
        LazyZip, OrderedMap,
    };
}

/// Sequence, n-gram, combinatorics, and deterministic graph utilities.
pub mod util {
    // DD:DQ-14 — Explicitly re-export layer-0 pure utility functions and constants.
    pub use nltk_infra::util::{
        MAX_EVERYGRAMS_DEFAULT_LEN, MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW, PadOptions, bigrams,
        bigrams_with_options, breadth_first, choose, everygrams, flatten, invert_dict,
        invert_graph, ngrams, ngrams_with_options, pad_sequence, pad_sequence_with, pairwise,
        skipgrams, transitive_closure, trigrams, trigrams_with_options, unique_list,
    };
}

/// Filesystem sandbox containment and archive member path validation.
pub mod pathsec {
    // DD:DQ-14 — Explicitly re-export layer-0 path security primitives.
    pub use nltk_infra::pathsec::{SafePath, SafeRoot, validate_archive_member_path};
}

/// Resource-bounded regular expression wrapper preventing ReDoS and memory exhaustion.
pub mod redos {
    // DD:DQ-14 — Explicitly re-export layer-0 ReDoS protection types and default bounds.
    pub use nltk_infra::redos::{
        BoundedRegex, DEFAULT_COMPILED_SIZE_LIMIT, DEFAULT_DFA_SIZE_LIMIT, DEFAULT_MAX_INPUT_LEN,
        DEFAULT_MAX_PATTERN_LEN, RedosLimits,
    };
}
