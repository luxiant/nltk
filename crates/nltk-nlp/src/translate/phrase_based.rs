//! Phrase extraction from word-aligned parallel sentences (Koehn, 2010).
//!
//! Enforces `NlpLimits::max_phrase_len` (default 256, CVE-2026-12870) when `max_phrase_length`
//! is defaulted (`0`) to prevent cubic O(n^3) blowup on long sentence pairs.

use std::collections::BTreeSet;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

/// Extracted phrase tuple: `((src_start, src_end), (trg_start, trg_end), src_phrase, trg_phrase)`.
pub type ExtractedPhrase = ((usize, usize), (usize, usize), String, String);

#[allow(clippy::too_many_arguments)]
fn extract_consistent(
    f_start: usize,
    f_end: Option<usize>,
    e_start: usize,
    e_end: usize,
    alignment: &[(usize, usize)],
    f_aligned: &BTreeSet<usize>,
    srctext: &[&str],
    trgtext: &[&str],
    trglen: usize,
    max_phrase_length: usize,
) -> BTreeSet<ExtractedPhrase> {
    let Some(f_end) = f_end else {
        return BTreeSet::new();
    };
    for &(e, f) in alignment {
        if (f_start <= f && f <= f_end) && (e < e_start || e > e_end) {
            return BTreeSet::new();
        }
    }

    let mut phrases = BTreeSet::new();
    let mut fs_opt = Some(f_start);
    while let Some(fs) = fs_opt {
        let mut fe = f_end.min(f_start.saturating_add(max_phrase_length).saturating_sub(1));
        loop {
            let src_phrase = srctext[e_start..=e_end].join(" ");
            let trg_phrase = trgtext[fs..=fe].join(" ");
            phrases.insert(((e_start, e_end + 1), (fs, fe + 1), src_phrase, trg_phrase));
            fe += 1;
            if fe >= trglen || f_aligned.contains(&fe) {
                break;
            }
        }
        if fs == 0 {
            fs_opt = None;
        } else {
            let prev = fs - 1;
            if f_aligned.contains(&prev) {
                fs_opt = None;
            } else {
                fs_opt = Some(prev);
            }
        }
    }
    phrases
}

// DD:DQ-112 — Enforce NlpLimits::max_phrase_len (default 256) against cubic phrase blowup (CVE-2026-12870).
// DD:DQ-115 — Extract all alignment-consistent phrase pairs deterministically into a BTreeSet.
/// Extract all alignment-consistent phrase pairs using explicit [`NlpLimits`].
///
/// Passing `max_phrase_length == 0` expands to `max(srclen, trglen)` provided it does not
/// exceed `limits.max_phrase_len` (default 256, CWE-770).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn phrase_extraction_with_limits(
    srctext: &str,
    trgtext: &str,
    alignment: &[(usize, usize)],
    max_phrase_length: usize,
    limits: &NlpLimits,
) -> Result<BTreeSet<ExtractedPhrase>> {
    limits.validate()?;
    let src_tokens: Vec<&str> = srctext.split_whitespace().collect();
    let trg_tokens: Vec<&str> = trgtext.split_whitespace().collect();
    let srclen = src_tokens.len();
    let trglen = trg_tokens.len();

    for &(e, f) in alignment {
        if e >= srclen || f >= trglen {
            return Err(NltkError::invalid_argument(
                "alignment",
                format!(
                    "alignment point ({e}, {f}) out of bounds for lengths ({srclen}, {trglen})"
                ),
            ));
        }
    }

    let effective_max = if max_phrase_length == 0 {
        let full = srclen.max(trglen);
        if full > limits.max_phrase_len {
            return Err(NltkError::invalid_argument(
                "max_phrase_length",
                format!(
                    "default max_phrase_length expands to {full}, exceeding max_phrase_len limit {}",
                    limits.max_phrase_len
                ),
            ));
        }
        full
    } else {
        max_phrase_length
    };

    if effective_max == 0 || srclen == 0 || trglen == 0 {
        return Ok(BTreeSet::new());
    }

    let f_aligned: BTreeSet<usize> = alignment.iter().map(|&(_, j)| j).collect();
    let mut bp = BTreeSet::new();

    for e_start in 0..srclen {
        let max_idx = srclen.min(e_start.saturating_add(effective_max));
        for e_end in e_start..max_idx {
            let mut f_start = trglen.saturating_sub(1);
            let mut f_end: Option<usize> = None;
            for &(e, f) in alignment {
                if e_start <= e && e <= e_end {
                    f_start = f_start.min(f);
                    f_end = Some(f_end.map_or(f, |cur| cur.max(f)));
                }
            }
            let phrases = extract_consistent(
                f_start,
                f_end,
                e_start,
                e_end,
                alignment,
                &f_aligned,
                &src_tokens,
                &trg_tokens,
                trglen,
                effective_max,
            );
            bp.extend(phrases);
        }
    }

    Ok(bp)
}

/// Extract all alignment-consistent phrase pairs using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn phrase_extraction(
    srctext: &str,
    trgtext: &str,
    alignment: &[(usize, usize)],
    max_phrase_length: usize,
) -> Result<BTreeSet<ExtractedPhrase>> {
    phrase_extraction_with_limits(
        srctext,
        trgtext,
        alignment,
        max_phrase_length,
        &NlpLimits::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phrase_extraction_matches_nltk_doctest_24_phrases() {
        let src = "michael assumes that he will stay in the house";
        let trg = "michael geht davon aus , dass er im haus bleibt";
        let align = [
            (0, 0),
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 5),
            (3, 6),
            (4, 9),
            (5, 9),
            (6, 7),
            (7, 7),
            (8, 8),
        ];
        let phrases = phrase_extraction(src, trg, &align, 0).unwrap();
        assert_eq!(phrases.len(), 24);
        assert!(phrases.contains(&((4, 6), (9, 10), "will stay".to_owned(), "bleibt".to_owned())));
    }

    #[test]
    fn phrase_extraction_enforces_default_cap_cve_2026_12870() {
        let src = (0..257)
            .map(|i| format!("s{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let trg = (0..257)
            .map(|i| format!("t{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let align: Vec<(usize, usize)> = (0..257).map(|i| (i, i)).collect();
        assert!(phrase_extraction(&src, &trg, &align, 0).is_err());
        let bounded = phrase_extraction(&src, &trg, &align, 3).unwrap();
        assert!(!bounded.is_empty());
    }
}
