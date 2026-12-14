//! Word Sense Disambiguation (WSD) using the classic Lesk (1986) algorithm.
//!
//! Provides a stateless three-tier entry point hierarchy ([`lesk_with`], [`lesk_with_finder`],
//! [`lesk`]) without global WordNet singletons, preserving Python `nltk.wsd.lesk` overlap
//! scoring, POS filtering, and first-candidate tie-breaking.
//!
//! # Examples
//!
//! ```rust
//! use std::fs;
//! use nltk_resf_corpus::reader::CorpusRoot;
//! use nltk_resf_corpus::reader::wordnet::{WordNetCorpusReader, WordNetPos};
//! use nltk_resf_infra::pathsec::SafeRoot;
//! use nltk_resf_nlp::wsd::lesk_with;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let dir = std::env::temp_dir().join(format!("nltk_resf_wsd_doc_{}", std::process::id()));
//! let _ = fs::remove_dir_all(&dir);
//! fs::create_dir_all(&dir).expect("create temp dir");
//! fs::write(
//!     dir.join("data.noun"),
//!     "00001000 01 n 01 bank 0 000 | financial institution holding money\n\
//!      00002000 01 n 01 bank 0 000 | sloping river shore\n",
//! ).expect("write data.noun");
//! fs::write(dir.join("index.noun"), "bank n 2 0 2 0 00001000 00002000\n").expect("write index.noun");
//!
//! let wn = WordNetCorpusReader::new(CorpusRoot::Directory(SafeRoot::new(&dir)?))?;
//! let sense = lesk_with(&wn, &["deposit", "money", "at", "bank"], "bank", Some(WordNetPos::Noun), None, "eng")?
//!     .expect("matching synset");
//! assert!(sense.definition().contains("money"));
//! let _ = fs::remove_dir_all(&dir);
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeSet;

use nltk_resf_corpus::loaders::wordnet_with_finder;
use nltk_resf_corpus::reader::wordnet::{Synset, WordNetCorpusReader, WordNetPos};
use nltk_resf_infra::Result;
use nltk_resf_infra::data::DataFinder;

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
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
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
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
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
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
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
        // DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
        let finder = {
            let env_dirs: Vec<PathBuf> = std::env::var_os("NLTK_DATA")
                .map(|val| {
                    std::env::split_paths(&val)
                        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                        .collect()
                })
                .unwrap_or_default();
            if !env_dirs.is_empty() {
                DataFinder::new(env_dirs)
            } else {
                let packages = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../../nltk-original/nltk_data/packages");
                if !packages.is_dir() {
                    return;
                }
                DataFinder::new(vec![packages])
            }
        };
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
