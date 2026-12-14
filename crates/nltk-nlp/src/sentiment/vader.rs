//! Rule-based VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment analysis.
//!
//! Pure safe Rust implementation of Hutto & Gilbert (2014) matching Python NLTK's
//! `nltk.sentiment.vader` without global paths or regex backtracking.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};

// DD:DQ-113 — Expose empirically derived VADER intensity constants matching NLTK vader.py.
/// Empirically derived mean sentiment intensity rating increase for booster words.
pub const B_INCR: f64 = 0.293;

/// Empirically derived mean sentiment intensity rating decrease for dampener words.
pub const B_DECR: f64 = -0.293;

/// Empirically derived mean sentiment intensity rating increase for ALLCAPS emphasis.
pub const C_INCR: f64 = 0.733;

/// Scalar multiplier applied when a sentiment-bearing token is negated.
pub const N_SCALAR: f64 = -0.74;

/// Default normalization alpha used to map raw valence sums into `[-1.0, 1.0]`.
pub const VADER_NORMALIZE_ALPHA: f64 = 15.0;

/// Canonical NLTK data resource path for the VADER sentiment lexicon.
pub const VADER_LEXICON_RESOURCE: &str = "sentiment/vader_lexicon/vader_lexicon.txt";

/// Negation words recognized by VADER.
pub const NEGATE: &[&str] = &[
    "aint",
    "arent",
    "cannot",
    "cant",
    "couldnt",
    "darent",
    "didnt",
    "doesnt",
    "ain't",
    "aren't",
    "can't",
    "couldn't",
    "daren't",
    "didn't",
    "doesn't",
    "dont",
    "hadnt",
    "hasnt",
    "havent",
    "isnt",
    "mightnt",
    "mustnt",
    "neither",
    "don't",
    "hadn't",
    "hasn't",
    "haven't",
    "isn't",
    "mightn't",
    "mustn't",
    "neednt",
    "needn't",
    "never",
    "none",
    "nope",
    "nor",
    "not",
    "nothing",
    "nowhere",
    "oughtnt",
    "shant",
    "shouldnt",
    "uhuh",
    "wasnt",
    "werent",
    "oughtn't",
    "shan't",
    "shouldn't",
    "uh-uh",
    "wasn't",
    "weren't",
    "without",
    "wont",
    "wouldnt",
    "won't",
    "wouldn't",
    "rarely",
    "seldom",
    "despite",
];

/// Booster and dampener degree adverbs paired with their scalar valence deltas.
pub const BOOSTER_DICT: &[(&str, f64)] = &[
    ("absolutely", B_INCR),
    ("amazingly", B_INCR),
    ("awfully", B_INCR),
    ("completely", B_INCR),
    ("considerably", B_INCR),
    ("decidedly", B_INCR),
    ("deeply", B_INCR),
    ("effing", B_INCR),
    ("enormously", B_INCR),
    ("entirely", B_INCR),
    ("especially", B_INCR),
    ("exceptionally", B_INCR),
    ("extremely", B_INCR),
    ("fabulously", B_INCR),
    ("flipping", B_INCR),
    ("flippin", B_INCR),
    ("fricking", B_INCR),
    ("frickin", B_INCR),
    ("frigging", B_INCR),
    ("friggin", B_INCR),
    ("fully", B_INCR),
    ("fucking", B_INCR),
    ("greatly", B_INCR),
    ("hella", B_INCR),
    ("highly", B_INCR),
    ("hugely", B_INCR),
    ("incredibly", B_INCR),
    ("intensely", B_INCR),
    ("majorly", B_INCR),
    ("more", B_INCR),
    ("most", B_INCR),
    ("particularly", B_INCR),
    ("purely", B_INCR),
    ("quite", B_INCR),
    ("really", B_INCR),
    ("remarkably", B_INCR),
    ("so", B_INCR),
    ("substantially", B_INCR),
    ("thoroughly", B_INCR),
    ("totally", B_INCR),
    ("tremendously", B_INCR),
    ("uber", B_INCR),
    ("unbelievably", B_INCR),
    ("unusually", B_INCR),
    ("utterly", B_INCR),
    ("very", B_INCR),
    ("almost", B_DECR),
    ("barely", B_DECR),
    ("hardly", B_DECR),
    ("just enough", B_DECR),
    ("kind of", B_DECR),
    ("kinda", B_DECR),
    ("kindof", B_DECR),
    ("kind-of", B_DECR),
    ("less", B_DECR),
    ("little", B_DECR),
    ("marginally", B_DECR),
    ("occasionally", B_DECR),
    ("partly", B_DECR),
    ("scarcely", B_DECR),
    ("slightly", B_DECR),
    ("somewhat", B_DECR),
    ("sort of", B_DECR),
    ("sorta", B_DECR),
    ("sortof", B_DECR),
    ("sort-of", B_DECR),
];

/// Special-case sentiment idioms overriding constituent token valences.
pub const SPECIAL_CASE_IDIOMS: &[(&str, f64)] = &[
    ("the shit", 3.0),
    ("the bomb", 3.0),
    ("bad ass", 1.5),
    ("yeah right", -2.0),
    ("cut the mustard", 2.0),
    ("kiss of death", -1.5),
    ("hand to mouth", -2.0),
];

/// Leading/trailing punctuation tokens stripped from non-emoticon words by [`SentiText`].
pub const PUNC_LIST: &[&str] = &[
    ".", "!", "?", ",", ";", ":", "-", "'", "\"", "!!", "!!!", "??", "???", "?!?", "!?!", "?!?!",
    "!?!?",
];

fn is_negate_word(lower: &str) -> bool {
    NEGATE.contains(&lower)
}

fn booster_delta(lower: &str) -> Option<f64> {
    BOOSTER_DICT
        .iter()
        .find_map(|&(word, delta)| if word == lower { Some(delta) } else { None })
}

fn idiom_valence(seq: &str) -> Option<f64> {
    SPECIAL_CASE_IDIOMS
        .iter()
        .find_map(|&(idiom, val)| if idiom == seq { Some(val) } else { None })
}

fn is_all_upper(word: &str) -> bool {
    let mut has_cased = false;
    for ch in word.chars() {
        if ch.is_lowercase() {
            return false;
        }
        if ch.is_uppercase() {
            has_cased = true;
        }
    }
    has_cased
}

fn round_decimal(value: f64, scale: f64) -> f64 {
    let rounded = (value * scale).round_ties_even() / scale;
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Determine whether `input_words` contains a VADER negation cue.
pub fn negated(input_words: &[&str], include_nt: bool) -> bool {
    if input_words
        .iter()
        .any(|w| is_negate_word(&w.to_lowercase()))
    {
        return true;
    }
    if include_nt && input_words.iter().any(|w| w.to_lowercase().contains("n't")) {
        return true;
    }
    for pair in input_words.windows(2) {
        if pair[1].to_lowercase() == "least" && pair[0].to_lowercase() != "at" {
            return true;
        }
    }
    false
}

/// Normalize a raw VADER sentiment sum to `(-1.0, 1.0)` using `score / sqrt(score^2 + alpha)`.
pub fn normalize(score: f64, alpha: f64) -> f64 {
    score / ((score * score) + alpha).sqrt()
}

/// Compute the scalar booster/dampener adjustment contributed by a preceding token.
pub fn scalar_inc_dec(word: &str, valence: f64, is_cap_diff: bool) -> f64 {
    let word_lower = word.to_lowercase();
    let Some(mut scalar) = booster_delta(&word_lower) else {
        return 0.0;
    };
    if valence < 0.0 {
        scalar *= -1.0;
    }
    if is_all_upper(word) && is_cap_diff {
        if valence > 0.0 {
            scalar += C_INCR;
        } else {
            scalar -= C_INCR;
        }
    }
    scalar
}

// DD:DQ-113 — Represent VADER polarity output as a strongly typed value struct.
/// Sentiment intensity breakdown returned by [`SentimentIntensityAnalyzer::polarity_scores`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarityScores {
    /// Proportion of negative sentiment in `[0.0, 1.0]` (rounded to 3 decimals).
    pub neg: f64,
    /// Proportion of neutral sentiment in `[0.0, 1.0]` (rounded to 3 decimals).
    pub neu: f64,
    /// Proportion of positive sentiment in `[0.0, 1.0]` (rounded to 3 decimals).
    pub pos: f64,
    /// Normalized compound valence score in `[-1.0, 1.0]` (rounded to 4 decimals).
    pub compound: f64,
}

// DD:DQ-113 — Preserve VADER string-level preprocessing keeping emoticons and contractions.
/// String-level sentiment features extracted from raw input text for VADER scoring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentiText {
    text: String,
    words_and_emoticons: Vec<String>,
    is_cap_diff: bool,
}

impl SentiText {
    /// Preprocess `text` into punctuation-stripped tokens (preserving emoticons and contractions)
    /// and detect ALLCAPS differential emphasis.
    #[must_use]
    pub fn new(text: &str) -> Self {
        let words_and_emoticons = Self::compute_words_and_emoticons(text);
        let is_cap_diff = Self::allcap_differential(&words_and_emoticons);
        Self {
            text: text.to_owned(),
            words_and_emoticons,
            is_cap_diff,
        }
    }

    /// Return the original input text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Return the extracted words and emoticons.
    #[must_use]
    pub fn words_and_emoticons(&self) -> &[String] {
        &self.words_and_emoticons
    }

    /// Return `true` when some (but not all) tokens are ALLCAPS.
    #[must_use]
    pub fn is_cap_diff(&self) -> bool {
        self.is_cap_diff
    }

    /// Check whether some, but not all, tokens in `words` are ALLCAPS.
    #[must_use]
    pub fn allcap_differential(words: &[String]) -> bool {
        let allcap_words = words.iter().filter(|w| is_all_upper(w)).count();
        let cap_differential = words.len().saturating_sub(allcap_words);
        cap_differential > 0 && cap_differential < words.len()
    }

    fn words_plus_punc(text: &str) -> BTreeMap<String, String> {
        let no_punc_text: String = text
            .chars()
            .filter(|ch| !ch.is_ascii_punctuation())
            .collect();
        let words_only: BTreeSet<&str> = no_punc_text
            .split_whitespace()
            .filter(|w| w.chars().count() > 1)
            .collect();

        let mut words_punc_dict = BTreeMap::new();
        for &punc in PUNC_LIST {
            for &word in &words_only {
                let mut key = String::with_capacity(punc.len() + word.len());
                key.push_str(punc);
                key.push_str(word);
                words_punc_dict.insert(key, word.to_owned());
            }
        }
        for &word in &words_only {
            for &punc in PUNC_LIST {
                let mut key = String::with_capacity(word.len() + punc.len());
                key.push_str(word);
                key.push_str(punc);
                words_punc_dict.insert(key, word.to_owned());
            }
        }
        words_punc_dict
    }

    fn compute_words_and_emoticons(text: &str) -> Vec<String> {
        let words_punc_dict = Self::words_plus_punc(text);
        text.split_whitespace()
            .filter(|we| we.chars().count() > 1)
            .map(|we| {
                words_punc_dict
                    .get(we)
                    .cloned()
                    .unwrap_or_else(|| we.to_owned())
            })
            .collect()
    }
}

// DD:F-3 — Deterministic, immutable, Send + Sync VADER analyzer with zero global state.
// DD:DQ-113 — Provide stateless 3-tier loaders (from_lexicon_str, load, from_env) for VADER.
/// Rule-based VADER sentiment intensity analyzer.
#[derive(Debug, Clone)]
pub struct SentimentIntensityAnalyzer {
    lexicon: BTreeMap<String, f64>,
}

impl SentimentIntensityAnalyzer {
    /// Construct an analyzer from a pre-built deterministic lexicon map.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_lexicon(lexicon: BTreeMap<String, f64>) -> Result<Self> {
        for (word, &score) in &lexicon {
            if !score.is_finite() {
                return Err(NltkError::invalid_argument(
                    "lexicon",
                    format!("non-finite valence score for lexicon entry `{word}`"),
                ));
            }
        }
        Ok(Self { lexicon })
    }

    /// Parse a VADER TSV lexicon string (`word\tmeasure[\t...]`, accepting LF and CRLF).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_lexicon_str(content: &str) -> Result<Self> {
        let mut lexicon = BTreeMap::new();
        for (line_idx, raw_line) in content.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let Some(word) = cols.next() else {
                continue;
            };
            let Some(measure_str) = cols.next() else {
                return Err(NltkError::domain(
                    "sentiment",
                    format!(
                        "malformed VADER lexicon line {}: expected at least 2 tab-separated columns",
                        line_idx + 1
                    ),
                ));
            };
            let measure: f64 = measure_str.trim().parse().map_err(|_| {
                NltkError::domain(
                    "sentiment",
                    format!(
                        "invalid VADER valence `{measure_str}` on line {}",
                        line_idx + 1
                    ),
                )
            })?;
            if !measure.is_finite() {
                return Err(NltkError::domain(
                    "sentiment",
                    format!(
                        "non-finite VADER valence `{measure_str}` on line {}",
                        line_idx + 1
                    ),
                ));
            }
            lexicon.insert(word.to_owned(), measure);
        }
        if lexicon.is_empty() {
            return Err(NltkError::domain(
                "sentiment",
                "VADER lexicon contains no entries",
            ));
        }
        Ok(Self { lexicon })
    }

    /// Load the VADER lexicon through an explicit [`DataFinder`] (`sentiment/vader_lexicon`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn load(finder: &DataFinder) -> Result<Self> {
        let text = finder.load_text(VADER_LEXICON_RESOURCE)?;
        Self::from_lexicon_str(&text)
    }

    /// Load the VADER lexicon using [`DataFinder::from_env`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_env() -> Result<Self> {
        Self::load(&DataFinder::from_env())
    }

    /// Return the underlying lexicon table (`token -> mean valence`).
    #[must_use]
    pub fn lexicon(&self) -> &BTreeMap<String, f64> {
        &self.lexicon
    }

    /// Compute VADER negative, neutral, positive, and compound polarity scores for `text`.
    #[must_use]
    pub fn polarity_scores(&self, text: &str) -> PolarityScores {
        let sentitext = SentiText::new(text);
        let words_and_emoticons = sentitext.words_and_emoticons();

        // Precompute first index of each token in O(n) to prevent CWE-407 quadratic scans
        // while preserving exact NLTK first-index parity.
        let mut first_index: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, token) in words_and_emoticons.iter().enumerate() {
            first_index.entry(token.as_str()).or_insert(idx);
        }

        let mut sentiments = Vec::with_capacity(words_and_emoticons.len());
        for item in words_and_emoticons {
            let valence = 0.0;
            let i = first_index.get(item.as_str()).copied().unwrap_or(0);
            let item_lower = item.to_lowercase();
            let is_kind_of = i + 1 < words_and_emoticons.len()
                && item_lower == "kind"
                && words_and_emoticons[i + 1].to_lowercase() == "of";
            if is_kind_of || booster_delta(&item_lower).is_some() {
                sentiments.push(valence);
                continue;
            }
            let adjusted = self.sentiment_valence(valence, &sentitext, item, i);
            sentiments.push(adjusted);
        }

        Self::but_check(words_and_emoticons, &mut sentiments);
        Self::score_valence(&sentiments, text)
    }

    fn sentiment_valence(
        &self,
        mut valence: f64,
        sentitext: &SentiText,
        item: &str,
        i: usize,
    ) -> f64 {
        let is_cap_diff = sentitext.is_cap_diff();
        let words = sentitext.words_and_emoticons();
        let item_lower = item.to_lowercase();

        if let Some(&lex_valence) = self.lexicon.get(&item_lower) {
            valence = lex_valence;

            if is_all_upper(item) && is_cap_diff {
                if valence > 0.0 {
                    valence += C_INCR;
                } else {
                    valence -= C_INCR;
                }
            }

            for start_i in 0..3 {
                if i > start_i
                    && !self
                        .lexicon
                        .contains_key(&words[i - (start_i + 1)].to_lowercase())
                {
                    let mut s = scalar_inc_dec(&words[i - (start_i + 1)], valence, is_cap_diff);
                    if start_i == 1 && s != 0.0 {
                        s *= 0.95;
                    }
                    if start_i == 2 && s != 0.0 {
                        s *= 0.9;
                    }
                    valence += s;
                    valence = Self::never_check(valence, words, start_i, i);
                    if start_i == 2 {
                        valence = Self::idioms_check(valence, words, i);
                    }
                }
            }

            valence = self.least_check(valence, words, i);
        }

        valence
    }

    fn least_check(&self, mut valence: f64, words: &[String], i: usize) -> f64 {
        if i > 1 {
            let prev1 = words[i - 1].to_lowercase();
            if !self.lexicon.contains_key(&prev1) && prev1 == "least" {
                let prev2 = words[i - 2].to_lowercase();
                if prev2 != "at" && prev2 != "very" {
                    valence *= N_SCALAR;
                }
            }
        } else if i > 0 {
            let prev1 = words[i - 1].to_lowercase();
            if !self.lexicon.contains_key(&prev1) && prev1 == "least" {
                valence *= N_SCALAR;
            }
        }
        valence
    }

    fn but_check(words: &[String], sentiments: &mut [f64]) {
        if let Some(bi) = words.iter().position(|w| w.to_lowercase() == "but") {
            for (sidx, sentiment) in sentiments.iter_mut().enumerate() {
                if sidx < bi {
                    *sentiment *= 0.5;
                } else if sidx > bi {
                    *sentiment *= 1.5;
                }
            }
        }
    }

    fn idioms_check(mut valence: f64, words: &[String], i: usize) -> f64 {
        let onezero = format!("{} {}", words[i - 1], words[i]);
        let twoonezero = format!("{} {} {}", words[i - 2], words[i - 1], words[i]);
        let twoone = format!("{} {}", words[i - 2], words[i - 1]);
        let threetwoone = format!("{} {} {}", words[i - 3], words[i - 2], words[i - 1]);
        let threetwo = format!("{} {}", words[i - 3], words[i - 2]);

        for seq in [&onezero, &twoonezero, &twoone, &threetwoone, &threetwo] {
            if let Some(val) = idiom_valence(seq) {
                valence = val;
                break;
            }
        }

        if words.len().saturating_sub(1) > i {
            let zeroone = format!("{} {}", words[i], words[i + 1]);
            if let Some(val) = idiom_valence(&zeroone) {
                valence = val;
            }
        }
        if words.len().saturating_sub(1) > i + 1 {
            let zeroonetwo = format!("{} {} {}", words[i], words[i + 1], words[i + 2]);
            if let Some(val) = idiom_valence(&zeroonetwo) {
                valence = val;
            }
        }

        if booster_delta(&threetwo).is_some() || booster_delta(&twoone).is_some() {
            valence += B_DECR;
        }
        valence
    }

    fn never_check(mut valence: f64, words: &[String], start_i: usize, i: usize) -> f64 {
        if start_i == 0 {
            if negated(&[words[i - 1].as_str()], true) {
                valence *= N_SCALAR;
            }
        } else if start_i == 1 {
            if words[i - 2] == "never" && (words[i - 1] == "so" || words[i - 1] == "this") {
                valence *= 1.5;
            } else if negated(&[words[i - (start_i + 1)].as_str()], true) {
                valence *= N_SCALAR;
            }
        } else if start_i == 2 {
            // Preserve exact Python operator precedence: (A and B) or C.
            let special = (words[i - 3] == "never"
                && (words[i - 2] == "so" || words[i - 2] == "this"))
                || (words[i - 1] == "so" || words[i - 1] == "this");
            if special {
                valence *= 1.25;
            } else if negated(&[words[i - (start_i + 1)].as_str()], true) {
                valence *= N_SCALAR;
            }
        }
        valence
    }

    fn amplify_ep(text: &str) -> f64 {
        let ep_count = text.chars().filter(|&c| c == '!').count().min(4);
        (ep_count as f64) * 0.292
    }

    fn amplify_qm(text: &str) -> f64 {
        let qm_count = text.chars().filter(|&c| c == '?').count();
        if qm_count > 1 {
            if qm_count <= 3 {
                (qm_count as f64) * 0.18
            } else {
                0.96
            }
        } else {
            0.0
        }
    }

    fn punctuation_emphasis(text: &str) -> f64 {
        Self::amplify_ep(text) + Self::amplify_qm(text)
    }

    fn sift_sentiment_scores(sentiments: &[f64]) -> (f64, f64, usize) {
        let mut pos_sum = 0.0;
        let mut neg_sum = 0.0;
        let mut neu_count = 0usize;
        for &score in sentiments {
            if score > 0.0 {
                pos_sum += score + 1.0;
            }
            if score < 0.0 {
                neg_sum += score - 1.0;
            }
            if score == 0.0 {
                neu_count += 1;
            }
        }
        (pos_sum, neg_sum, neu_count)
    }

    fn score_valence(sentiments: &[f64], text: &str) -> PolarityScores {
        if sentiments.is_empty() {
            return PolarityScores {
                neg: 0.0,
                neu: 0.0,
                pos: 0.0,
                compound: 0.0,
            };
        }

        let mut sum_s: f64 = sentiments.iter().sum();
        let punct_emph_amplifier = Self::punctuation_emphasis(text);
        if sum_s > 0.0 {
            sum_s += punct_emph_amplifier;
        } else if sum_s < 0.0 {
            sum_s -= punct_emph_amplifier;
        }

        let compound = normalize(sum_s, VADER_NORMALIZE_ALPHA);
        let (mut pos_sum, mut neg_sum, neu_count) = Self::sift_sentiment_scores(sentiments);

        if pos_sum > neg_sum.abs() {
            pos_sum += punct_emph_amplifier;
        } else if pos_sum < neg_sum.abs() {
            neg_sum -= punct_emph_amplifier;
        }

        let total = pos_sum + neg_sum.abs() + (neu_count as f64);
        let pos = (pos_sum / total).abs();
        let neg = (neg_sum / total).abs();
        let neu = ((neu_count as f64) / total).abs();

        PolarityScores {
            neg: round_decimal(neg, 1_000.0),
            neu: round_decimal(neu, 1_000.0),
            pos: round_decimal(pos, 1_000.0),
            compound: round_decimal(compound, 10_000.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn mini_analyzer() -> SentimentIntensityAnalyzer {
        let lex = "good\t1.9\t0.5\t[2,2]\r\nbad\t-2.5\t0.6\t[-3,-2]\r\nsmart\t1.7\t0.5\t[2]\r\nhandsome\t2.2\t0.5\t[2]\r\nfunny\t1.9\t0.5\t[2]\r\nhorrible\t-2.5\t0.5\t[-2]\r\nshit\t-2.6\t0.5\t[-3]\r\n:)\t2.0\t0.5\t[2]\r\n:d\t2.3\t0.5\t[2]";
        SentimentIntensityAnalyzer::from_lexicon_str(lex).unwrap()
    }

    #[test]
    fn vader_synthetic_rules_and_error_handling() {
        let sid = mini_analyzer();
        assert_eq!(
            sid.polarity_scores(""),
            PolarityScores {
                neg: 0.0,
                neu: 0.0,
                pos: 0.0,
                compound: 0.0
            }
        );
        let good = sid.polarity_scores("The book was good.");
        assert!((good.compound - 0.4404).abs() < 1e-4);
        let kind_of = sid.polarity_scores("The book was kind of good.");
        assert!((kind_of.compound - 0.3832).abs() < 1e-4);
        let emoticons = sid.polarity_scores(":) and :D");
        assert!((emoticons.compound - 0.7925).abs() < 1e-4);
        let idiom = sid.polarity_scores("VADER sentiment analysis is the shit.");
        assert!(idiom.compound > 0.5);
        let neg_shift = sid.polarity_scores("good, but bad");
        assert!(neg_shift.compound < 0.0);

        // Corrupt lexicon line fails with Domain error.
        assert!(matches!(
            SentimentIntensityAnalyzer::from_lexicon_str("only_one_col"),
            Err(NltkError::Domain { module, .. }) if module == "sentiment"
        ));
        assert!(matches!(
            SentimentIntensityAnalyzer::from_lexicon_str("word\tNaN"),
            Err(NltkError::Domain { module, .. }) if module == "sentiment"
        ));
    }

    #[test]
    fn vader_live_golden_parity_when_archive_present() {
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
        if finder.find(VADER_LEXICON_RESOURCE).is_err() {
            return;
        }
        let sid = SentimentIntensityAnalyzer::load(&finder).unwrap();
        // Real vader_lexicon.txt has 7,517 lines with 15 duplicate keys -> 7,502 unique entries.
        assert_eq!(sid.lexicon().len(), 7502);

        let cases = [
            (
                "VADER is smart, handsome, and funny.",
                0.0,
                0.254,
                0.746,
                0.8316,
            ),
            (
                "VADER is smart, handsome, and funny!",
                0.0,
                0.248,
                0.752,
                0.8439,
            ),
            (
                "VADER is very smart, handsome, and funny.",
                0.0,
                0.299,
                0.701,
                0.8545,
            ),
            (
                "VADER is VERY SMART, handsome, and FUNNY.",
                0.0,
                0.246,
                0.754,
                0.9227,
            ),
            (
                "VADER is VERY SMART, handsome, and FUNNY!!!",
                0.0,
                0.233,
                0.767,
                0.9342,
            ),
            (
                "VADER is VERY SMART, really handsome, and INCREDIBLY FUNNY!!!",
                0.0,
                0.294,
                0.706,
                0.9469,
            ),
            ("The book was good.", 0.0, 0.508, 0.492, 0.4404),
            ("The book was kind of good.", 0.0, 0.657, 0.343, 0.3832),
            (
                "The plot was good, but the characters are uncompelling and the dialog is not great.",
                0.327,
                0.579,
                0.094,
                -0.7042,
            ),
            ("A really bad, horrible book.", 0.791, 0.209, 0.0, -0.8211),
            (
                "At least it isn't a horrible book.",
                0.0,
                0.637,
                0.363,
                0.431,
            ),
            (":) and :D", 0.0, 0.124, 0.876, 0.7925),
            ("", 0.0, 0.0, 0.0, 0.0),
            (
                "VADER sentiment analysis is the shit.",
                0.0,
                0.556,
                0.444,
                0.6124,
            ),
            (
                "Sentiment analysis with VADER has never been this good.",
                0.0,
                0.703,
                0.297,
                0.5228,
            ),
            (
                "Warren Beatty has never been so entertaining.",
                0.0,
                0.616,
                0.384,
                0.5777,
            ),
            (
                "The script is not fantastic, but the acting is decent and the cinematography is EXCELLENT!",
                0.092,
                0.607,
                0.301,
                0.7565,
            ),
        ];

        for (sentence, exp_neg, exp_neu, exp_pos, exp_compound) in cases {
            let s = sid.polarity_scores(sentence);
            assert_eq!(s.neg, exp_neg, "neg mismatch for `{sentence}`");
            assert_eq!(s.neu, exp_neu, "neu mismatch for `{sentence}`");
            assert_eq!(s.pos, exp_pos, "pos mismatch for `{sentence}`");
            assert_eq!(
                s.compound, exp_compound,
                "compound mismatch for `{sentence}`"
            );
        }
    }
}
