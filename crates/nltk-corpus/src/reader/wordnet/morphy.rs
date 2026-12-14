//! WordNet morphological base-form analyzer (`morphy`).

use std::collections::BTreeSet;

use nltk_resf_infra::{NltkError, Result};

use super::store::WordNetStore;
use super::{POS_LIST, WordNetPos};

// DD:DQ-85 — Implement Princeton WordNet morphological suffix substitution rules in pure Rust.
/// Morphological suffix substitutions per WordNet part of speech.
pub(crate) fn substitutions_for_pos(pos: WordNetPos) -> &'static [(&'static str, &'static str)] {
    match pos {
        WordNetPos::Noun => &[
            ("s", ""),
            ("ses", "s"),
            ("ves", "f"),
            ("xes", "x"),
            ("zes", "z"),
            ("ches", "ch"),
            ("shes", "sh"),
            ("men", "man"),
            ("ies", "y"),
        ],
        WordNetPos::Verb => &[
            ("s", ""),
            ("ies", "y"),
            ("es", "e"),
            ("es", ""),
            ("ed", "e"),
            ("ed", ""),
            ("ing", "e"),
            ("ing", ""),
        ],
        WordNetPos::Adjective | WordNetPos::AdjectiveSatellite => {
            &[("er", ""), ("est", ""), ("er", "e"), ("est", "e")]
        }
        WordNetPos::Adverb => &[],
    }
}

/// Return all candidate base forms found in WordNet for `form` and `pos` (mirrors `WordNetCorpusReader._morphy`).
pub(crate) fn morphy_candidates(
    store: &WordNetStore,
    form: &str,
    pos: WordNetPos,
    check_exceptions: bool,
) -> Result<Vec<String>> {
    if form.chars().count() > store.limits.max_morphy_word_len {
        return Err(NltkError::invalid_argument(
            "form",
            format!(
                "morphy input length exceeds max_morphy_word_len ({})",
                store.limits.max_morphy_word_len
            ),
        ));
    }

    let lower = form.to_lowercase();
    let derived: Vec<String> = if check_exceptions
        && let Some(exc_map) = store.exception_map.get(&pos)
        && let Some(exc_forms) = exc_map.get(&lower)
    {
        exc_forms.clone()
    } else {
        let rules = substitutions_for_pos(pos);
        let mut out = Vec::new();
        for &(old, new) in rules {
            if let Some(stem) = lower.strip_suffix(old) {
                let mut candidate = String::with_capacity(stem.len() + new.len());
                candidate.push_str(stem);
                candidate.push_str(new);
                out.push(candidate);
            }
        }
        out
    };

    let mut result = Vec::new();
    let mut seen = BTreeSet::new();
    for cand in std::iter::once(lower).chain(derived) {
        if let Some(pos_map) = store.lemma_pos_offset_map.get(&cand)
            && pos_map.get(&pos).is_some_and(|offs| !offs.is_empty())
            && seen.insert(cand.clone())
        {
            result.push(cand);
        }
    }
    Ok(result)
}

/// Return the first morphological base form found in WordNet (mirrors `WordNetCorpusReader.morphy`).
pub(crate) fn morphy(
    store: &WordNetStore,
    form: &str,
    pos: Option<WordNetPos>,
    check_exceptions: bool,
) -> Result<Option<String>> {
    if let Some(p) = pos {
        let candidates = morphy_candidates(store, form, p, check_exceptions)?;
        return Ok(candidates.into_iter().next());
    }

    for p in POS_LIST {
        let candidates = morphy_candidates(store, form, p, check_exceptions)?;
        if let Some(first) = candidates.into_iter().next() {
            return Ok(Some(first));
        }
    }
    Ok(None)
}
