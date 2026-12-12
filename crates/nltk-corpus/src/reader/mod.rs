//! Standard corpus reader traits, block utilities, and concrete format readers.

pub mod api;
pub mod bracket_parse;
pub mod categorized_sents;
pub mod chunked;
pub mod cmudict;
pub mod conll;
pub mod dependency;
pub mod framenet;
pub mod knbc;
pub mod nombank;
pub mod opinion_lexicon;
pub mod plaintext;
pub mod propbank;
pub mod semcor;
pub mod sentiwordnet;
pub mod string_category;
pub mod tagged;
pub mod twitter;
pub mod util;
pub mod verbnet;
pub mod wordlist;
pub mod wordnet;
pub mod xmldocs;

pub use crate::reader::api::{
    CategorizedCorpusReader, CategoryMap, CategorySource, CorpusBase, CorpusFilter, CorpusReader,
    CorpusRoot, FileIdSpec,
};
pub use crate::reader::bracket_parse::{
    BracketParseCorpusReader, BracketParseOptions, CategorizedBracketParseCorpusReader,
    DetectBlocks,
};
pub use crate::reader::categorized_sents::CategorizedSentencesCorpusReader;
pub use crate::reader::chunked::{
    ChunkNode, ChunkTree, ChunkedCorpusReader, ChunkedOptions, ChunkedParaSplit, ChunkedSentSplit,
    tagstr2tree,
};
pub use crate::reader::cmudict::CMUDictCorpusReader;
pub use crate::reader::conll::{
    ConllChunkCorpusReader, ConllChunkNode, ConllChunkTree, ConllColumn, ConllCorpusReader,
    ConllOptions, IobToken, SrlSpan,
};
pub use crate::reader::dependency::DependencyCorpusReader;
pub use crate::reader::framenet::{
    AnnotationLabel, AnnotationSet, FeRelation, Frame, FrameElement, FrameIndexEntry,
    FrameNetCorpusReader, FrameRelation, FrameRelationType, FulltextDoc, FulltextDocIndexEntry,
    FulltextSentence, Lexeme, LexicalUnit, LexicalUnitIndexEntry, SemType,
};
pub use crate::reader::knbc::{KNBCorpusReader, KnbMorph, default_knbc_morphs2str};
pub use crate::reader::nombank::{NomBankCorpusReader, NombankInstance};
pub use crate::reader::opinion_lexicon::OpinionLexiconCorpusReader;
pub use crate::reader::plaintext::{
    CategorizedPlaintextCorpusReader, PlaintextCorpusReader, PlaintextOptions,
};
pub use crate::reader::propbank::{
    PropBankCorpusReader, PropbankInflection, PropbankInstance, PropbankPointer, PropbankRole,
    PropbankRoleset, strip_wsj_prefix,
};
pub use crate::reader::semcor::{SemcorCorpusReader, SemcorTagMode};
pub use crate::reader::sentiwordnet::{SentiSynset, SentiWordNetCorpusReader};
pub use crate::reader::string_category::StringCategoryCorpusReader;
pub use crate::reader::tagged::{
    CategorizedTaggedCorpusReader, TaggedCorpusReader, TaggedOptions, TaggedWord, str2tuple,
    tuple2str,
};
pub use crate::reader::twitter::TwitterCorpusReader;
pub use crate::reader::util::{
    CorpusBlockIter, CorpusView, read_blankline_block, read_blankline_block_with_limit,
    read_line_block, read_line_block_with_limit, read_regexp_block, read_sexpr_block,
    read_whitespace_block, read_wordpunct_block, tagged_treebank_para_block_reader,
};
pub use crate::reader::verbnet::{
    SUPPORTED_VERBNET_VERSIONS, VerbNetClass, VerbNetCorpusReader, VerbNetFrame, VerbNetMember,
    VerbNetRestriction, VerbNetSemanticArg, VerbNetSemanticPred, VerbNetSyntaxElement,
    VerbNetThemRole,
};
pub use crate::reader::wordlist::{
    StopwordsCorpusReader, SwadeshCorpusReader, WordListCorpusReader, curly_variants,
};
pub use crate::reader::wordnet::{
    ADJ, ADJ_SAT, ADV, Lemma, LemmaKey, NOUN, POS_LIST, Synset, SynsetId, VERB, VERB_FRAME_STRINGS,
    WORDNET_INF, WordNetCorpusReader, WordNetICCorpusReader, WordNetIc, WordNetPos,
    information_content, parse_wordnet_ic_str,
};
pub use crate::reader::xmldocs::XMLCorpusReader;
