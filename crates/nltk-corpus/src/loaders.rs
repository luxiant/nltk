//! Two-tier stateless corpus loaders (`<name>_with_finder(&DataFinder)` and `<name>()`).
//!
//! Replaces Python NLTK's global `LazyCorpusLoader` singletons with explicit, thread-safe,
//! test-isolated resource loading.

use std::collections::BTreeMap;
use std::sync::Arc;

use nltk_infra::Result;
use nltk_infra::data::DataFinder;
use nltk_text::tokenize::WhitespaceTokenizer;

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
use crate::reader::knbc::KNBCorpusReader;
use crate::reader::opinion_lexicon::OpinionLexiconCorpusReader;
use crate::reader::plaintext::{
    CategorizedPlaintextCorpusReader, PlaintextCorpusReader, PlaintextOptions,
};
use crate::reader::string_category::StringCategoryCorpusReader;
use crate::reader::tagged::{CategorizedTaggedCorpusReader, TaggedOptions};
use crate::reader::twitter::TwitterCorpusReader;
use crate::reader::wordlist::{StopwordsCorpusReader, SwadeshCorpusReader, WordListCorpusReader};
use crate::reader::xmldocs::XMLCorpusReader;

// DD:DQ-76 — Provide stateless 2-tier loaders (<name>_with_finder and <name>) for 22 standard corpora.

/// Load the `stopwords` corpus using an explicit [`DataFinder`].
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
pub fn stopwords() -> Result<StopwordsCorpusReader> {
    stopwords_with_finder(&DataFinder::from_env())
}

/// Load the `words` word-list corpus using an explicit [`DataFinder`].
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
pub fn words() -> Result<WordListCorpusReader> {
    words_with_finder(&DataFinder::from_env())
}

/// Load the `names` word-list corpus using an explicit [`DataFinder`].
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
pub fn names() -> Result<WordListCorpusReader> {
    names_with_finder(&DataFinder::from_env())
}

/// Load the `cmudict` pronouncing dictionary using an explicit [`DataFinder`].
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
pub fn cmudict() -> Result<CMUDictCorpusReader> {
    cmudict_with_finder(&DataFinder::from_env())
}

/// Load the categorized POS-tagged `brown` corpus using an explicit [`DataFinder`].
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
pub fn brown() -> Result<CategorizedTaggedCorpusReader> {
    brown_with_finder(&DataFinder::from_env())
}

/// Load the `gutenberg` plaintext corpus using an explicit [`DataFinder`].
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
pub fn gutenberg() -> Result<PlaintextCorpusReader> {
    gutenberg_with_finder(&DataFinder::from_env())
}

/// Load the categorized `reuters` plaintext corpus using an explicit [`DataFinder`].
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
pub fn reuters() -> Result<CategorizedPlaintextCorpusReader> {
    reuters_with_finder(&DataFinder::from_env())
}

/// Load the categorized `movie_reviews` plaintext corpus using an explicit [`DataFinder`].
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
pub fn movie_reviews() -> Result<CategorizedPlaintextCorpusReader> {
    movie_reviews_with_finder(&DataFinder::from_env())
}

/// Load the Penn Treebank sample (`treebank/combined`) using an explicit [`DataFinder`].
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
pub fn treebank() -> Result<BracketParseCorpusReader> {
    treebank_with_finder(&DataFinder::from_env())
}

/// Load the chunked Penn Treebank sample (`treebank/tagged`) using an explicit [`DataFinder`].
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
pub fn treebank_chunk() -> Result<ChunkedCorpusReader> {
    treebank_chunk_with_finder(&DataFinder::from_env())
}

/// Load the raw plaintext Penn Treebank sample (`treebank/raw`) using an explicit [`DataFinder`].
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
pub fn treebank_raw() -> Result<PlaintextCorpusReader> {
    treebank_raw_with_finder(&DataFinder::from_env())
}

/// Load the `conll2000` chunking corpus using an explicit [`DataFinder`].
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
pub fn conll2000() -> Result<ConllChunkCorpusReader> {
    conll2000_with_finder(&DataFinder::from_env())
}

/// Load the `conll2002` named-entity chunking corpus using an explicit [`DataFinder`].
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
pub fn conll2002() -> Result<ConllChunkCorpusReader> {
    conll2002_with_finder(&DataFinder::from_env())
}

/// Load the `dependency_treebank` corpus using an explicit [`DataFinder`].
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
pub fn dependency_treebank() -> Result<DependencyCorpusReader> {
    dependency_treebank_with_finder(&DataFinder::from_env())
}

/// Load the `shakespeare` XML corpus using an explicit [`DataFinder`].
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
pub fn shakespeare() -> Result<XMLCorpusReader> {
    shakespeare_with_finder(&DataFinder::from_env())
}

/// Load the Japanese `knbc` (`knbc/corpus1`, EUC-JP) corpus using an explicit [`DataFinder`].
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
pub fn knbc() -> Result<KNBCorpusReader> {
    knbc_with_finder(&DataFinder::from_env())
}

/// Load the comparative `swadesh` corpus using an explicit [`DataFinder`].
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
pub fn swadesh() -> Result<SwadeshCorpusReader> {
    swadesh_with_finder(&DataFinder::from_env())
}

/// Load the `opinion_lexicon` corpus using an explicit [`DataFinder`].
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
pub fn opinion_lexicon() -> Result<OpinionLexiconCorpusReader> {
    opinion_lexicon_with_finder(&DataFinder::from_env())
}

/// Load the `sentence_polarity` corpus using an explicit [`DataFinder`].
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
pub fn sentence_polarity() -> Result<CategorizedSentencesCorpusReader> {
    sentence_polarity_with_finder(&DataFinder::from_env())
}

/// Load the `subjectivity` corpus using an explicit [`DataFinder`].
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
pub fn subjectivity() -> Result<CategorizedSentencesCorpusReader> {
    subjectivity_with_finder(&DataFinder::from_env())
}

/// Load the `qc` question-classification corpus using an explicit [`DataFinder`].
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
pub fn qc() -> Result<StringCategoryCorpusReader> {
    qc_with_finder(&DataFinder::from_env())
}

/// Load the local JSON `twitter_samples` corpus using an explicit [`DataFinder`].
pub fn twitter_samples_with_finder(finder: &DataFinder) -> Result<TwitterCorpusReader> {
    let limits = CorpusLimits::default();
    let root = CorpusRoot::open_with_limits(finder, "corpora/twitter_samples", &limits)?;
    TwitterCorpusReader::with_options(
        root,
        FileIdSpec::pattern(r".*\.json"),
        Arc::new(nltk_text::tokenize::TweetTokenizer::new()),
        CorpusEncoding::Utf8,
        limits,
    )
}

/// Load the `twitter_samples` corpus via [`DataFinder::from_env`].
pub fn twitter_samples() -> Result<TwitterCorpusReader> {
    twitter_samples_with_finder(&DataFinder::from_env())
}
