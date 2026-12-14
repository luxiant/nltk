//! Paice (1994) stemming evaluation statistics (UI, OI, SW, ERRT)
//! with O(n) inverted word-to-stem indexing (CWE-770 guard).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

/// Collect the deterministic set of all words appearing as values in `lemmas`.
// DD:F-3 — Deterministic BTreeSet union of lemma word lists.
// DD:DQ-65 — Pure-Rust get_words_from_dictionary matching nltk.metrics.paice.
#[must_use]
pub fn get_words_from_dictionary(lemmas: &BTreeMap<String, Vec<String>>) -> BTreeSet<String> {
    let mut words = BTreeSet::new();
    for group in lemmas.values() {
        for word in group {
            words.insert(word.clone());
        }
    }
    words
}

fn truncate_words(words: &BTreeSet<String>, cut_len: usize) -> BTreeMap<String, Vec<String>> {
    let mut stems: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for word in words {
        let stem: String = word.chars().take(cut_len).collect();
        stems.entry(stem).or_default().push(word.clone());
    }
    stems
}

fn count_intersection(l1: ((f64, f64), (f64, f64)), l2: ((f64, f64), (f64, f64))) -> (f64, f64) {
    let ((x1, y1), (x2, y2)) = l1;
    let ((x3, y3), (x4, y4)) = l2;
    let denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if denom == 0.0 && x1 == 0.0 && x2 == 0.0 && x3 == 0.0 && x4 == 0.0 {
        return (0.0, y4);
    }
    let x = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom;
    let y = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom;
    (x, y)
}

fn get_derivative(coord: (f64, f64)) -> f64 {
    if coord.0 == 0.0 {
        f64::INFINITY
    } else {
        coord.1 / coord.0
    }
}

/// Build an inverted index from word -> list of stems containing it in O(N) time (CWE-770 fix).
fn build_stem_index(
    stems: &BTreeMap<String, Vec<String>>,
) -> (BTreeMap<String, Vec<usize>>, Vec<usize>) {
    let mut word_to_stems: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut stem_sizes = Vec::with_capacity(stems.len());
    for (stem_idx, words) in stems.values().enumerate() {
        stem_sizes.push(words.len());
        let unique: BTreeSet<&String> = words.iter().collect();
        for w in unique {
            word_to_stems.entry(w.clone()).or_default().push(stem_idx);
        }
    }
    (word_to_stems, stem_sizes)
}

fn calculate_cut(
    lemma_words: &[String],
    word_to_stems: &BTreeMap<String, Vec<usize>>,
    stem_sizes: &[usize],
) -> (f64, f64) {
    let lemma_len = lemma_words.len();
    let mut cut_per_stem: BTreeMap<usize, usize> = BTreeMap::new();
    let unique: BTreeSet<&String> = lemma_words.iter().collect();
    for word in unique {
        if let Some(stem_ids) = word_to_stems.get(word.as_str()) {
            for &sid in stem_ids {
                *cut_per_stem.entry(sid).or_insert(0) += 1;
            }
        }
    }
    let mut umt = 0.0_f64;
    let mut wmt = 0.0_f64;
    for (sid, cut_count) in cut_per_stem {
        umt += (cut_count * lemma_len.saturating_sub(cut_count)) as f64;
        wmt += (cut_count * stem_sizes[sid].saturating_sub(cut_count)) as f64;
    }
    (umt, wmt)
}

fn calculate_totals(
    lemmas: &BTreeMap<String, Vec<String>>,
    stems: &BTreeMap<String, Vec<String>>,
) -> (f64, f64, f64, f64) {
    let n: usize = lemmas.values().map(Vec::len).sum();
    let mut gdmt = 0.0_f64;
    let mut gdnt = 0.0_f64;
    let mut gumt = 0.0_f64;
    let mut gwmt = 0.0_f64;

    let (word_to_stems, stem_sizes) = build_stem_index(stems);
    for lemma_words in lemmas.values() {
        let lc = lemma_words.len();
        gdmt += (lc * lc.saturating_sub(1)) as f64;
        gdnt += (lc * n.saturating_sub(lc)) as f64;
        let (umt, wmt) = calculate_cut(lemma_words, &word_to_stems, &stem_sizes);
        gumt += umt;
        gwmt += wmt;
    }

    (gumt / 2.0, gdmt / 2.0, gwmt / 2.0, gdnt / 2.0)
}

fn compute_indexes(gumt: f64, gdmt: f64, gwmt: f64, gdnt: f64) -> (f64, f64, f64) {
    let ui = if gdmt == 0.0 { 0.0 } else { gumt / gdmt };
    let oi = if gdnt == 0.0 { 0.0 } else { gwmt / gdnt };
    let sw = if ui == 0.0 {
        if oi == 0.0 { f64::NAN } else { f64::INFINITY }
    } else {
        oi / ui
    };
    (ui, oi, sw)
}

/// Paice (1994) stemmer evaluation metrics (UI, OI, SW, ERRT) and truncation curve coordinates.
// DD:F-3 — Deterministic BTreeMap storage and linear inverted stem indexing.
// DD:DQ-65 — Pure-Rust Paice evaluator matching nltk.metrics.paice.
#[derive(Debug, Clone)]
pub struct Paice {
    /// Global Unachieved Merge Total.
    pub gumt: f64,
    /// Global Desired Merge Total.
    pub gdmt: f64,
    /// Global Wrongly-Merged Total.
    pub gwmt: f64,
    /// Global Desired Non-merge Total.
    pub gdnt: f64,
    /// Understemming Index (`gumt / gdmt`).
    pub ui: f64,
    /// Overstemming Index (`gwmt / gdnt`).
    pub oi: f64,
    /// Stemming Weight (`oi / ui`).
    pub sw: f64,
    /// Error-Rate Relative to Truncation.
    pub errt: f64,
    /// `(UI, OI)` coordinates along the truncation line up to the intersection segment.
    pub coords: Vec<(f64, f64)>,
}

impl Paice {
    /// Compute Paice evaluation statistics from `lemmas` and `stems` groupings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        lemmas: &BTreeMap<String, Vec<String>>,
        stems: &BTreeMap<String, Vec<String>>,
    ) -> Result<Self> {
        let words = get_words_from_dictionary(lemmas);
        if words.is_empty() {
            return Err(NltkError::invalid_argument(
                "lemmas",
                "Paice requires at least one word in lemmas",
            ));
        }

        let (gumt, gdmt, gwmt, gdnt) = calculate_totals(lemmas, stems);
        let (ui, oi, sw) = compute_indexes(gumt, gdmt, gwmt, gdnt);

        let max_len = words.iter().map(|w| w.chars().count()).max().unwrap_or(0);
        let mut coords: Vec<(f64, f64)> = Vec::new();
        for cut_len in 0..=max_len {
            let truncated = truncate_words(&words, cut_len);
            let (tgumt, tgdmt, tgwmt, tgdnt) = calculate_totals(lemmas, &truncated);
            let (tui, toi, _) = compute_indexes(tgumt, tgdmt, tgwmt, tgdnt);
            let pair = (tui, toi);
            if !coords.contains(&pair) {
                coords.push(pair);
            }
            if pair == (0.0, 0.0) {
                break;
            }
            if coords.len() >= 2 && pair.0 > 0.0 {
                let d1 = get_derivative(coords[coords.len() - 2]);
                let d2 = get_derivative(coords[coords.len() - 1]);
                if d1 >= sw && sw >= d2 {
                    break;
                }
            }
        }

        let errt = if coords.contains(&(0.0, 0.0)) {
            if (ui, oi) != (0.0, 0.0) {
                f64::INFINITY
            } else {
                f64::NAN
            }
        } else if (ui, oi) == (0.0, 0.0) {
            0.0
        } else if coords.len() >= 2 {
            let seg = (coords[coords.len() - 2], coords[coords.len() - 1]);
            let inter = count_intersection(((0.0, 0.0), (ui, oi)), seg);
            let op = (ui * ui + oi * oi).sqrt();
            let ot = (inter.0 * inter.0 + inter.1 * inter.1).sqrt();
            op / ot
        } else {
            f64::NAN
        };

        Ok(Self {
            gumt,
            gdmt,
            gwmt,
            gdnt,
            ui,
            oi,
            sw,
            errt,
            coords,
        })
    }
}

impl fmt::Display for Paice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Global Unachieved Merge Total (GUMT): {}", self.gumt)?;
        writeln!(f, "Global Desired Merge Total (GDMT): {}", self.gdmt)?;
        writeln!(f, "Global Wrongly-Merged Total (GWMT): {}", self.gwmt)?;
        writeln!(f, "Global Desired Non-merge Total (GDNT): {}", self.gdnt)?;
        writeln!(f, "Understemming Index (GUMT / GDMT): {}", self.ui)?;
        writeln!(f, "Overstemming Index (GWMT / GDNT): {}", self.oi)?;
        writeln!(f, "Stemming Weight (OI / UI): {}", self.sw)?;
        writeln!(f, "Error-Rate Relative to Truncation (ERRT): {}", self.errt)?;
        let coord_str: Vec<String> = self
            .coords
            .iter()
            .map(|(a, b)| format!("({a}, {b})"))
            .collect();
        write!(f, "Truncation line: {}", coord_str.join(" "))
    }
}
