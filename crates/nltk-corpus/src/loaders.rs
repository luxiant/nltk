//! Two-tier stateless corpus loaders (`<name>_with_finder(&DataFinder)` and `<name>()`).
//!
//! Replaces Python NLTK's global `LazyCorpusLoader` singletons with explicit, thread-safe,
//! test-isolated resource loading backed by [`DataFinder`].
//!
//! # Examples
//!
//! ```rust,no_run
//! use nltk_resf_corpus::loaders::stopwords_with_finder;
//! use nltk_resf_infra::data::DataFinder;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let finder = DataFinder::from_env();
//! let reader = stopwords_with_finder(&finder)?;
//! let english = reader.words(Some(&["english"]))?;
//! assert!(!english.is_empty());
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;

use nltk_resf_infra::Result;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_text::tokenize::WhitespaceTokenizer;

use crate::encoding::CorpusEncoding;
use crate::limits::CorpusLimits;
use crate::reader::api::{CategorySource, CorpusRoot, FileIdSpec};
use crate::reader::bracket_parse::{BracketParseCorpusReader, BracketParseOptions};
use crate::reader::categorized_sents::CategorizedSentencesCorpusReader;
use crate::reader::chunked::{
    ChunkedCorpusReader, ChunkedOptions, ChunkedParaSplit, ChunkedSentSplit,
};
use crate::reader::cmudict::CMUDictCorpusReader;
use crate::reader::conll::{ConllChunkCorpusReader, ConllOptions};
use crate::reader::dependency::DependencyCorpusReader;
use crate::reader::framenet::FrameNetCorpusReader;
use crate::reader::knbc::KNBCorpusReader;
use crate::reader::nombank::NomBankCorpusReader;
use crate::reader::opinion_lexicon::OpinionLexiconCorpusReader;
use crate::reader::plaintext::{
    CategorizedPlaintextCorpusReader, PlaintextCorpusReader, PlaintextOptions,
};
use crate::reader::propbank::PropBankCorpusReader;
use crate::reader::semcor::SemcorCorpusReader;
use crate::reader::sentiwordnet::SentiWordNetCorpusReader;
use crate::reader::string_category::StringCategoryCorpusReader;
use crate::reader::tagged::{CategorizedTaggedCorpusReader, TaggedOptions};
use crate::reader::twitter::TwitterCorpusReader;
use crate::reader::verbnet::VerbNetCorpusReader;
use crate::reader::wordlist::{StopwordsCorpusReader, SwadeshCorpusReader, WordListCorpusReader};
use crate::reader::wordnet::{WordNetCorpusReader, WordNetICCorpusReader};
use crate::reader::xmldocs::XMLCorpusReader;

// DD:DQ-76 — Provide stateless 2-tier loaders (<name>_with_finder and <name>) for 22 standard corpora.

/// Load the `stopwords` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn stopwords_with_finder(finder: &DataFinder) -> Result<StopwordsCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/stopwords", &limits)?;
    StopwordsCorpusReader::with_options(
        root,
        FileIdSpec::filtered(None::<String>, true, true),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `stopwords` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn stopwords() -> Result<StopwordsCorpusReader> {
    stopwords_with_finder(&DataFinder::from_env())
}

/// Load the `words` word-list corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn words_with_finder(finder: &DataFinder) -> Result<WordListCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/words", &limits)?;
    WordListCorpusReader::with_options(
        root,
        FileIdSpec::filtered(None::<String>, true, true),
        CorpusEncoding::Ascii,
        limits,
    )
}

/// Load the `words` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn words() -> Result<WordListCorpusReader> {
    words_with_finder(&DataFinder::from_env())
}

/// Load the `names` word-list corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn names_with_finder(finder: &DataFinder) -> Result<WordListCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/names", &limits)?;
    WordListCorpusReader::with_options(
        root,
        FileIdSpec::filtered(Some(r".*\.txt"), true, true),
        CorpusEncoding::Ascii,
        limits,
    )
}

/// Load the `names` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn names() -> Result<WordListCorpusReader> {
    names_with_finder(&DataFinder::from_env())
}

/// Load the `cmudict` pronouncing dictionary using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn cmudict_with_finder(finder: &DataFinder) -> Result<CMUDictCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/cmudict", &limits)?;
    CMUDictCorpusReader::with_options(
        root,
        FileIdSpec::list(["cmudict"]),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `cmudict` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn cmudict() -> Result<CMUDictCorpusReader> {
    cmudict_with_finder(&DataFinder::from_env())
}

/// Load the categorized POS-tagged `brown` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn brown_with_finder(finder: &DataFinder) -> Result<CategorizedTaggedCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/brown", &limits)?;
    CategorizedTaggedCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"c[a-z]\d\d"),
        CategorySource::File {
            fileid: "cats.txt".to_owned(),
            delimiter: None,
        },
        TaggedOptions::new()
            .with_encoding(CorpusEncoding::Ascii)
            .with_limits(limits),
    )
}

/// Load the `brown` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn brown() -> Result<CategorizedTaggedCorpusReader> {
    brown_with_finder(&DataFinder::from_env())
}

/// Load the `gutenberg` plaintext corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn gutenberg_with_finder(finder: &DataFinder) -> Result<PlaintextCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/gutenberg", &limits)?;
    PlaintextCorpusReader::with_options(
        root,
        FileIdSpec::filtered(Some(r".*\.txt"), true, false),
        PlaintextOptions::new()
            .with_encoding(CorpusEncoding::Latin1)
            .with_limits(limits),
    )
}

/// Load the `gutenberg` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn gutenberg() -> Result<PlaintextCorpusReader> {
    gutenberg_with_finder(&DataFinder::from_env())
}

/// Load the categorized `reuters` plaintext corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn reuters_with_finder(finder: &DataFinder) -> Result<CategorizedPlaintextCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/reuters", &limits)?;
    CategorizedPlaintextCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"(training|test)/.*"),
        CategorySource::File {
            fileid: "cats.txt".to_owned(),
            delimiter: None,
        },
        PlaintextOptions::new()
            .with_encoding(CorpusEncoding::Iso8859_2)
            .with_limits(limits),
    )
}

/// Load the `reuters` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn reuters() -> Result<CategorizedPlaintextCorpusReader> {
    reuters_with_finder(&DataFinder::from_env())
}

/// Load the categorized `movie_reviews` plaintext corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn movie_reviews_with_finder(finder: &DataFinder) -> Result<CategorizedPlaintextCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/movie_reviews", &limits)?;
    CategorizedPlaintextCorpusReader::with_options(
        root,
        FileIdSpec::filtered(Some(r".*\.txt"), true, false),
        CategorySource::Pattern(r"(neg|pos)/.*".to_owned()),
        PlaintextOptions::new()
            .with_encoding(CorpusEncoding::Ascii)
            .with_limits(limits),
    )
}

/// Load the `movie_reviews` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn movie_reviews() -> Result<CategorizedPlaintextCorpusReader> {
    movie_reviews_with_finder(&DataFinder::from_env())
}

/// Load the Penn Treebank sample (`treebank/combined`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn treebank_with_finder(finder: &DataFinder) -> Result<BracketParseCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/treebank/combined", &limits)?;
    BracketParseCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"wsj_.*\.mrg"),
        BracketParseOptions::new()
            .with_encoding(CorpusEncoding::Ascii)
            .with_limits(limits),
    )
}

/// Load the `treebank` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn treebank() -> Result<BracketParseCorpusReader> {
    treebank_with_finder(&DataFinder::from_env())
}

/// Load the chunked Penn Treebank sample (`treebank/tagged`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn treebank_chunk_with_finder(finder: &DataFinder) -> Result<ChunkedCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/treebank/tagged", &limits)?;
    ChunkedCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"wsj_.*\.pos"),
        ChunkedOptions::new()
            .with_sent_split(ChunkedSentSplit::TreebankTagged)
            .with_para_split(ChunkedParaSplit::TreebankEquals)
            .with_encoding(CorpusEncoding::Ascii)
            .with_limits(limits),
    )
}

/// Load the `treebank_chunk` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn treebank_chunk() -> Result<ChunkedCorpusReader> {
    treebank_chunk_with_finder(&DataFinder::from_env())
}

/// Load the raw plaintext Penn Treebank sample (`treebank/raw`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn treebank_raw_with_finder(finder: &DataFinder) -> Result<PlaintextCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/treebank/raw", &limits)?;
    PlaintextCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"wsj_.*"),
        PlaintextOptions::new()
            .with_encoding(CorpusEncoding::Iso8859_2)
            .with_limits(limits),
    )
}

/// Load the `treebank_raw` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn treebank_raw() -> Result<PlaintextCorpusReader> {
    treebank_raw_with_finder(&DataFinder::from_env())
}

/// Load the `conll2000` chunking corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn conll2000_with_finder(finder: &DataFinder) -> Result<ConllChunkCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/conll2000", &limits)?;
    ConllChunkCorpusReader::with_options(
        root,
        FileIdSpec::list(["train.txt", "test.txt"]),
        ConllOptions::new()
            .with_chunk_types(["NP", "VP", "PP"])
            .with_encoding(CorpusEncoding::Ascii)
            .with_limits(limits),
    )
}

/// Load the `conll2000` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn conll2000() -> Result<ConllChunkCorpusReader> {
    conll2000_with_finder(&DataFinder::from_env())
}

/// Load the `conll2002` named-entity chunking corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn conll2002_with_finder(finder: &DataFinder) -> Result<ConllChunkCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/conll2002", &limits)?;
    ConllChunkCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r".*\.(test|train).*"),
        ConllOptions::new()
            .with_chunk_types(["LOC", "PER", "ORG", "MISC"])
            .with_encoding(CorpusEncoding::Utf8)
            .with_limits(limits),
    )
}

/// Load the `conll2002` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn conll2002() -> Result<ConllChunkCorpusReader> {
    conll2002_with_finder(&DataFinder::from_env())
}

/// Load the `dependency_treebank` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn dependency_treebank_with_finder(finder: &DataFinder) -> Result<DependencyCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/dependency_treebank", &limits)?;
    DependencyCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r".*\.dp"),
        CorpusEncoding::Ascii,
        limits,
    )
}

/// Load the `dependency_treebank` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn dependency_treebank() -> Result<DependencyCorpusReader> {
    dependency_treebank_with_finder(&DataFinder::from_env())
}

/// Load the `shakespeare` XML corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn shakespeare_with_finder(finder: &DataFinder) -> Result<XMLCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/shakespeare", &limits)?;
    XMLCorpusReader::with_options(
        root,
        FileIdSpec::filtered(Some(r".*\.xml"), true, false),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `shakespeare` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn shakespeare() -> Result<XMLCorpusReader> {
    shakespeare_with_finder(&DataFinder::from_env())
}

/// Load the Japanese `knbc` (`knbc/corpus1`, EUC-JP) corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn knbc_with_finder(finder: &DataFinder) -> Result<KNBCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/knbc/corpus1", &limits)?;
    KNBCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r".*/KN.*"),
        CorpusEncoding::EucJp,
        limits,
    )
}

/// Load the `knbc` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn knbc() -> Result<KNBCorpusReader> {
    knbc_with_finder(&DataFinder::from_env())
}

/// Load the comparative `swadesh` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn swadesh_with_finder(finder: &DataFinder) -> Result<SwadeshCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/swadesh", &limits)?;
    SwadeshCorpusReader::with_options(
        root,
        FileIdSpec::filtered(None::<String>, true, true),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `swadesh` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn swadesh() -> Result<SwadeshCorpusReader> {
    swadesh_with_finder(&DataFinder::from_env())
}

/// Load the `opinion_lexicon` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn opinion_lexicon_with_finder(finder: &DataFinder) -> Result<OpinionLexiconCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/opinion_lexicon", &limits)?;
    OpinionLexiconCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"\w+\-words\.txt"),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `opinion_lexicon` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn opinion_lexicon() -> Result<OpinionLexiconCorpusReader> {
    opinion_lexicon_with_finder(&DataFinder::from_env())
}

/// Load the `sentence_polarity` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn sentence_polarity_with_finder(
    finder: &DataFinder,
) -> Result<CategorizedSentencesCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/sentence_polarity", &limits)?;
    CategorizedSentencesCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"rt-polarity\.(neg|pos)"),
        CategorySource::Pattern(r"rt-polarity\.(neg|pos)".to_owned()),
        Arc::new(WhitespaceTokenizer::new()),
        None,
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `sentence_polarity` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn sentence_polarity() -> Result<CategorizedSentencesCorpusReader> {
    sentence_polarity_with_finder(&DataFinder::from_env())
}

/// Load the `subjectivity` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn subjectivity_with_finder(finder: &DataFinder) -> Result<CategorizedSentencesCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/subjectivity", &limits)?;
    let mut cat_map = BTreeMap::new();
    cat_map.insert("quote.tok.gt9.5000".to_owned(), vec!["subj".to_owned()]);
    cat_map.insert("plot.tok.gt9.5000".to_owned(), vec!["obj".to_owned()]);
    CategorizedSentencesCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"(quote\.tok\.gt9|plot\.tok\.gt9)\.5000"),
        CategorySource::Map(cat_map),
        Arc::new(WhitespaceTokenizer::new()),
        None,
        CorpusEncoding::Latin1,
        limits,
    )
}

/// Load the `subjectivity` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn subjectivity() -> Result<CategorizedSentencesCorpusReader> {
    subjectivity_with_finder(&DataFinder::from_env())
}

/// Load the `qc` question-classification corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn qc_with_finder(finder: &DataFinder) -> Result<StringCategoryCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/qc", &limits)?;
    StringCategoryCorpusReader::with_options(
        root,
        FileIdSpec::list(["train.txt", "test.txt"]),
        " ",
        CorpusEncoding::Iso8859_2,
        limits,
    )
}

/// Load the `qc` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn qc() -> Result<StringCategoryCorpusReader> {
    qc_with_finder(&DataFinder::from_env())
}

/// Load the local JSON `twitter_samples` corpus using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn twitter_samples_with_finder(finder: &DataFinder) -> Result<TwitterCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/twitter_samples", &limits)?;
    TwitterCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r".*\.json"),
        Arc::new(nltk_resf_text::tokenize::TweetTokenizer::new()),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `twitter_samples` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn twitter_samples() -> Result<TwitterCorpusReader> {
    twitter_samples_with_finder(&DataFinder::from_env())
}

// DD:DQ-85 — Provide stateless 2-tier loaders for WordNet 3.0, WordNet 3.1, and optional OMW-1.4 attachment.
// DD:DQ-86 — Provide stateless 2-tier loader for corpora/wordnet_ic.
// DD:DQ-88 — Provide stateless 2-tier loaders for SentiWordNet, PropBank, VerbNet, and FrameNet.
// DD:DQ-89 — Provide stateless 2-tier loaders for NomBank and SemCor.

/// Load Princeton WordNet 3.0 (`corpora/wordnet`) using an explicit [`DataFinder`].
///
/// Automatically attaches `corpora/omw-1.4` when present in `finder`.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn wordnet_with_finder(finder: &DataFinder) -> Result<WordNetCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/wordnet", &limits)?;
    let omw_root = CorpusRoot::open_with_limits(finder, "corpora/omw-1.4", &limits).ok();
    WordNetCorpusReader::with_options(root, omw_root, None, limits)
}

/// Load Princeton WordNet 3.0 via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn wordnet() -> Result<WordNetCorpusReader> {
    wordnet_with_finder(&DataFinder::from_env())
}

/// Load Princeton WordNet 3.1 (`corpora/wordnet31`) using an explicit [`DataFinder`].
///
/// Automatically attaches `corpora/omw-1.4` mapped via `corpora/wordnet` (`index.sense`) when both exist.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn wordnet31_with_finder(finder: &DataFinder) -> Result<WordNetCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/wordnet31", &limits)?;
    let omw_root = CorpusRoot::open_with_limits(finder, "corpora/omw-1.4", &limits).ok();
    let wn30_root = if omw_root.is_some() {
        CorpusRoot::open_with_limits(finder, "corpora/wordnet", &limits).ok()
    } else {
        None
    };
    WordNetCorpusReader::with_options(root, omw_root, wn30_root.as_ref(), limits)
}

/// Load Princeton WordNet 3.1 via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn wordnet31() -> Result<WordNetCorpusReader> {
    wordnet31_with_finder(&DataFinder::from_env())
}

/// Load the WordNet Information Content corpus (`corpora/wordnet_ic`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn wordnet_ic_with_finder(finder: &DataFinder) -> Result<WordNetICCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/wordnet_ic", &limits)?;
    WordNetICCorpusReader::with_options(root, FileIdSpec::pattern(r".*\.dat"), limits)
}

/// Load the `wordnet_ic` corpus via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn wordnet_ic() -> Result<WordNetICCorpusReader> {
    wordnet_ic_with_finder(&DataFinder::from_env())
}

/// Load SentiWordNet 3.0 (`corpora/sentiwordnet`) using an explicit [`DataFinder`].
///
/// Automatically links `corpora/wordnet` when available in `finder`.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn sentiwordnet_with_finder(finder: &DataFinder) -> Result<SentiWordNetCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/sentiwordnet", &limits)?;
    let reader = SentiWordNetCorpusReader::with_options(
        root,
        FileIdSpec::list(["SentiWordNet_3.0.0.txt"]),
        CorpusEncoding::Utf8,
        limits,
    )?;
    if let Ok(wn) = wordnet_with_finder(finder) {
        Ok(reader.with_wordnet(wn))
    } else {
        Ok(reader)
    }
}

/// Load `sentiwordnet` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn sentiwordnet() -> Result<SentiWordNetCorpusReader> {
    sentiwordnet_with_finder(&DataFinder::from_env())
}

/// Load PropBank (`corpora/propbank`) using an explicit [`DataFinder`].
///
/// Automatically attaches `corpora/treebank/combined` when available in `finder`.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn propbank_with_finder(finder: &DataFinder) -> Result<PropBankCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/propbank", &limits)?;
    let reader = PropBankCorpusReader::with_options(
        root,
        "prop.txt",
        FileIdSpec::pattern(r"frames/.*\.xml"),
        Some("verbs.txt".to_owned()),
        true,
        CorpusEncoding::Utf8,
        limits,
    )?;
    if let Ok(tb) = treebank_with_finder(finder) {
        Ok(reader.with_parse_corpus(tb))
    } else {
        Ok(reader)
    }
}

/// Load `propbank` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn propbank() -> Result<PropBankCorpusReader> {
    propbank_with_finder(&DataFinder::from_env())
}

/// Load VerbNet 2.1 (`corpora/verbnet`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn verbnet_with_finder(finder: &DataFinder) -> Result<VerbNetCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/verbnet", &limits)?;
    VerbNetCorpusReader::with_options(
        root,
        FileIdSpec::filtered(Some(r".*\.xml"), true, false),
        "2.1",
        limits,
    )
}

/// Load `verbnet` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn verbnet() -> Result<VerbNetCorpusReader> {
    verbnet_with_finder(&DataFinder::from_env())
}

/// Load VerbNet 3.x (`corpora/verbnet3`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn verbnet3_with_finder(finder: &DataFinder) -> Result<VerbNetCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/verbnet3", &limits)?;
    VerbNetCorpusReader::with_options(
        root,
        FileIdSpec::filtered(Some(r".*\.xml"), true, false),
        "3.2",
        limits,
    )
}

/// Load `verbnet3` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn verbnet3() -> Result<VerbNetCorpusReader> {
    verbnet3_with_finder(&DataFinder::from_env())
}

/// Load FrameNet 1.7 (`corpora/framenet_v17`) using an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn framenet_with_finder(finder: &DataFinder) -> Result<FrameNetCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/framenet_v17", &limits)?;
    FrameNetCorpusReader::with_options(root, limits)
}

/// Load `framenet` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn framenet() -> Result<FrameNetCorpusReader> {
    framenet_with_finder(&DataFinder::from_env())
}

/// Load NomBank 1.0 (`corpora/nombank.1.0`) using an explicit [`DataFinder`].
///
/// Automatically attaches `corpora/treebank/combined` when available in `finder`.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn nombank_with_finder(finder: &DataFinder) -> Result<NomBankCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/nombank.1.0", &limits)?;
    let reader = NomBankCorpusReader::with_options(
        root,
        "nombank.1.0",
        FileIdSpec::pattern(r"frames/.*\.xml"),
        Some("nombank.1.0.words".to_owned()),
        true,
        CorpusEncoding::Utf8,
        limits,
    )?;
    if let Ok(tb) = treebank_with_finder(finder) {
        Ok(reader.with_parse_corpus(tb))
    } else {
        Ok(reader)
    }
}

/// Load `nombank` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn nombank() -> Result<NomBankCorpusReader> {
    nombank_with_finder(&DataFinder::from_env())
}

/// Load SemCor (`corpora/semcor`) using an explicit [`DataFinder`].
///
/// Automatically attaches `corpora/wordnet` when available in `finder`.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn semcor_with_finder(finder: &DataFinder) -> Result<SemcorCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/semcor", &limits)?;
    let reader = SemcorCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r"brown./tagfiles/br-.*\.xml"),
        limits,
    )?;
    if let Ok(wn) = wordnet_with_finder(finder) {
        Ok(reader.with_wordnet(wn))
    } else {
        Ok(reader)
    }
}

/// Load `semcor` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox validation,
/// decoding, or configured corpus limits fail.
pub fn semcor() -> Result<SemcorCorpusReader> {
    semcor_with_finder(&DataFinder::from_env())
}
