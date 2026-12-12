//! Word Sense Disambiguation (WSD) using the classic Lesk (1986) algorithm.
//!
//! Provides a stateless 3-tier entry point hierarchy (`lesk_with`, `lesk_with_finder`, `lesk`)
//! without global WordNet singletons.

use std::collections::BTreeSet;

use nltk_corpus::loaders::wordnet_with_finder;
use nltk_corpus::reader::wordnet::{Synset, WordNetCorpusReader, WordNetPos};
use nltk_infra::Result;
use nltk_infra::data::DataFinder;

// DD:DQ-114 — Implement stateless Tier-1 Lesk WSD matching NLTK first-win tie-breaking and POS filtering.
/// Disambiguate `ambiguous_word` in `context_sentence` using an explicit [`WordNetCorpusReader`].
///
/// Matches Python `nltk.wsd.lesk`:
/// - Token overlap is computed between the exact set of tokens in `context_sentence` and
///   each candidate synset's whitespace-split English definition (`synset.definition().split_whitespace()`).
/// - When `synsets` is `None`, candidates are retrieved via `wn.synsets_in_lang(ambiguous_word, None, lang)`.
/// - When `pos` is `Some(p)`, candidates are filtered strictly by `ss.pos() == p`.
/// - Returns `Ok(None)` when no candidate synsets exist.
/// - On equal overlap counts, returns the **first** candidate synset (matching Python `max()`).
pub fn lesk_with(
    wn: &WordNetCorpusReader,
    context_sentence: &[&str],
    ambiguous_word: &str,
    pos: Option<WordNetPos>,
    synsets: Option<&[Synset]>,
    lang: &str,
) -> Result<Option<Synset>> {
    let context: BTreeSet<&str> = context_sentence.iter().copied().collect();

    let owned_candidates;
    let candidates: &[Synset] = match synsets {
        Some(list) => list,
        None => {
            owned_candidates = wn.synsets_in_lang(ambiguous_word, None, lang)?;
            &owned_candidates
        }
    };

    let mut best: Option<(usize, &Synset)> = None;
    for ss in candidates {
        if let Some(required_pos) = pos
            && ss.pos() != required_pos
        {
            continue;
        }
        let def_words: BTreeSet<&str> = ss.definition().split_whitespace().collect();
        let overlap = context.intersection(&def_words).count();
        match best {
            None => best = Some((overlap, ss)),
            Some((best_overlap, _)) if overlap > best_overlap => {
                best = Some((overlap, ss));
            }
            Some(_) => {}
        }
    }

    Ok(best.map(|(_, ss)| ss.clone()))
}

// DD:DQ-114 — Provide Tier-2 Lesk WSD loading WordNet through an explicit DataFinder.
/// Disambiguate `ambiguous_word` in `context_sentence` by loading WordNet through `finder`.
pub fn lesk_with_finder(
    finder: &DataFinder,
    context_sentence: &[&str],
    ambiguous_word: &str,
    pos: Option<WordNetPos>,
    lang: &str,
) -> Result<Option<Synset>> {
    let wn = wordnet_with_finder(finder)?;
    lesk_with(&wn, context_sentence, ambiguous_word, pos, None, lang)
}

// DD:DQ-114 — Provide Tier-3 Lesk WSD convenience entry point via DataFinder::from_env.
/// Disambiguate `ambiguous_word` in `context_sentence` using WordNet located via [`DataFinder::from_env`].
pub fn lesk(
    context_sentence: &[&str],
    ambiguous_word: &str,
    pos: Option<WordNetPos>,
    lang: &str,
) -> Result<Option<Synset>> {
    lesk_with_finder(
        &DataFinder::from_env(),
        context_sentence,
        ambiguous_word,
        pos,
        lang,
    )
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn lesk_live_wordnet_golden_parity_when_archive_present() {
        let packages = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../nltk-original/nltk_data/packages");
        if !packages.is_dir() {
            return;
        }
        let finder = DataFinder::new(vec![packages]);
        if finder.find("corpora/wordnet/index.noun").is_err() {
            return;
        }
        let wn = wordnet_with_finder(&finder).unwrap();
        let sent = [
            "I", "went", "to", "the", "bank", "to", "deposit", "money", ".",
        ];

        let noun_sense = lesk_with(&wn, &sent, "bank", Some(WordNetPos::Noun), None, "eng")
            .unwrap()
            .unwrap();
        assert_eq!(noun_sense.name(), "depository_financial_institution.n.01");

        let any_sense = lesk_with(&wn, &sent, "bank", None, None, "eng")
            .unwrap()
            .unwrap();
        assert_eq!(any_sense.name(), "depository_financial_institution.n.01");

        let none_sense = lesk_with(&wn, &sent, "nonexistent_word_xyz", None, None, "eng").unwrap();
        assert!(none_sense.is_none());
    }
}
