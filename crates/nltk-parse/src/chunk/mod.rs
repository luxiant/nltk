//! Shallow chunking framework ([`ChunkParserI`], [`RegexpParser`], [`ChunkScore`],
//! [`util`]) and stateless named-entity chunking ([`NEChunkParser`], [`ne_chunk`],
//! [`ne_chunk_sents`]).
//!
//! Mirrors Python `nltk.chunk` using linear-time `BoundedRegex` tag matching, bounded cascade
//! iterations, and non-pickle Maxent named-entity parameter tables.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_parse::chunk::{ChunkParserI, RegexpParser, tree2conlltags};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let parser = RegexpParser::new("NP: {<DT>?<JJ>*<NN>}")?;
//! let sent = [
//!     ("the".to_owned(), "DT".to_owned()),
//!     ("little".to_owned(), "JJ".to_owned()),
//!     ("cat".to_owned(), "NN".to_owned()),
//! ];
//! let tree = parser.parse(&sent)?;
//! let iob = tree2conlltags(&tree)?;
//! assert_eq!(iob[0].2, "B-NP");
//! assert_eq!(iob[2].2, "I-NP");
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod named_entity;
pub mod regexp;
pub mod util;

pub use api::{ChunkNode, ChunkParserI, ChunkTree};
pub use named_entity::{
    BINARY_NE_RESOURCE_DIR, MULTICLASS_NE_RESOURCE_DIR, MaxentNeChunker, NEChunkParser,
    NEChunkParserTagger, WORDS_EN_BASIC_RESOURCE, ne_chunk, ne_chunk_sents, ne_chunk_sents_with,
    ne_chunk_sents_with_finder, ne_chunk_with, ne_chunk_with_finder, shape, simplify_pos,
};
pub use regexp::{
    CHUNK_TAG_CHAR, ChunkString, DEFAULT_CHUNK_LABEL, DEFAULT_CHUNK_LOOP, DEFAULT_ROOT_LABEL,
    RegexpChunkParser, RegexpChunkRule, RegexpParser, tag_pattern2re_pattern,
    tag_pattern2re_pattern_with_limits,
};
pub use util::{
    ChunkScore, DEFAULT_CHUNK_F_ALPHA, DEFAULT_CHUNK_LABEL_PATTERN, DEFAULT_CHUNK_ROOT_LABEL,
    DEFAULT_CONLL_CHUNK_TYPES, DEFAULT_TAGSTR_CHUNK_LABEL, DEFAULT_TAGSTR_SEP, IeerDocument,
    IeerResult, accuracy, conllstr2tree, conlltags2tree, conlltags2tree_opt,
    from_corpus_chunk_tree, ieerstr2tree, tagstr2tree, to_corpus_chunk_tree, tree2conllstr,
    tree2conlltags,
};
