//! TextTiling topic-segmentation tokenizer (Hearst, 1997).
//!
//! Placed in `nltk-resf-nlp` so `nltk-resf-corpus` and `nltk-resf-text` remain strictly
//! unidirectional. Replaces `numpy` convolution and standard deviation with pure safe Rust
//! smoothing and provides stateless three-tier stopword configuration (`with_stopwords`,
//! `load`, `from_env`).

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_corpus::loaders::stopwords_with_finder;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::tokenize::TokenizerI;

/// Default pseudosentence size `w` (tokens per pseudosentence).
pub const DEFAULT_TEXTTILING_W: usize = 20;

/// Default block comparison window size `k` (pseudosentences per side).
pub const DEFAULT_TEXTTILING_K: usize = 10;

/// Default smoothing window width (`window_len = smoothing_width + 1`).
pub const DEFAULT_TEXTTILING_SMOOTHING_WIDTH: usize = 2;

/// Default number of smoothing passes.
pub const DEFAULT_TEXTTILING_SMOOTHING_ROUNDS: usize = 1;

/// Default minimum character distance between recognized paragraph breaks (`MIN_PARAGRAPH = 100`).
pub const MIN_PARAGRAPH_CHARS: usize = 100;

/// Maximum input text length in characters accepted by [`TextTilingTokenizer`] (CWE-407).
pub const MAX_TEXTTILING_TEXT_LEN: usize = 1_000_000;

// DD:DQ-16 — Mark extensible public TextTiling enums as #[non_exhaustive].
// DD:DQ-118 — Provide typed similarity method, cutoff policy, and static smoothing window allowlist.
/// Lexical similarity scoring method used at pseudosentence gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SimilarityMethod {
    /// Block cosine comparison over `k` pseudosentences on each side (Hearst, 1997, Sec. 3.1).
    #[default]
    BlockComparison,
    /// Vocabulary introduction counts normalized by `2 * w` (Hearst, 1997, Sec. 3.2).
    VocabularyIntroduction,
}

/// Depth-score boundary cutoff policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CutoffPolicy {
    /// Liberal cutoff: `avg - stdev`.
    Liberal,
    /// Conservative cutoff (default `HC`): `avg - stdev / 2.0`.
    #[default]
    Conservative,
}

/// Static allowlist of pure-Rust signal smoothing windows replacing `numpy.<window>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SmoothingWindow {
    /// Uniform moving average (`flat`).
    #[default]
    Flat,
    /// Raised cosine Hann window (`hanning`).
    Hanning,
    /// Raised cosine Hamming window (`hamming`).
    Hamming,
    /// Triangular Bartlett window (`bartlett`).
    Bartlett,
    /// Three-term cosine Blackman window (`blackman`).
    Blackman,
}

/// Diagnostic 4-tuple returned by [`TextTilingTokenizer::tokenize_demo`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextTilingDemoOutput {
    /// Raw lexical gap similarity scores.
    pub gap_scores: Vec<f64>,
    /// Smoothed gap similarity scores.
    pub smooth_scores: Vec<f64>,
    /// Peak-valley depth scores at each gap.
    pub depth_scores: Vec<f64>,
    /// Binary boundary indicator vector (`0` or `1`) per gap.
    pub segment_boundaries: Vec<u8>,
}

// DD:F-2 — Use Default + builder pattern for TextTilingConfig.
// DD:DQ-118 — Stateless configuration struct carrying explicit stopwords without global corpus reads.
/// Configuration for [`TextTilingTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextTilingConfig {
    /// Pseudosentence size `w` (default `20`).
    pub w: usize,
    /// Block size `k` in pseudosentences (default `10`).
    pub k: usize,
    /// Gap similarity method (default [`SimilarityMethod::BlockComparison`]).
    pub similarity_method: SimilarityMethod,
    /// Lowercased stopwords filtered before scoring.
    pub stopwords: BTreeSet<String>,
    /// Smoothing window width (`window_len = smoothing_width + 1`, default `2`).
    pub smoothing_width: usize,
    /// Smoothing window shape (default [`SmoothingWindow::Flat`]).
    pub smoothing_window: SmoothingWindow,
    /// Number of smoothing passes (default `1`).
    pub smoothing_rounds: usize,
    /// Boundary cutoff policy (default [`CutoffPolicy::Conservative`]).
    pub cutoff_policy: CutoffPolicy,
    /// Maximum accepted text length in characters (default `1_000_000`, CWE-407).
    pub max_text_len: usize,
}

impl Default for TextTilingConfig {
    fn default() -> Self {
        Self {
            w: DEFAULT_TEXTTILING_W,
            k: DEFAULT_TEXTTILING_K,
            similarity_method: SimilarityMethod::BlockComparison,
            stopwords: BTreeSet::new(),
            smoothing_width: DEFAULT_TEXTTILING_SMOOTHING_WIDTH,
            smoothing_window: SmoothingWindow::Flat,
            smoothing_rounds: DEFAULT_TEXTTILING_SMOOTHING_ROUNDS,
            cutoff_policy: CutoffPolicy::Conservative,
            max_text_len: MAX_TEXTTILING_TEXT_LEN,
        }
    }
}

impl TextTilingConfig {
    /// Create a default [`TextTilingConfig`] with an empty stopword set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set pseudosentence size `w`.
    #[must_use]
    pub fn with_w(mut self, w: usize) -> Self {
        self.w = w;
        self
    }

    /// Set block size `k`.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Set gap similarity scoring method.
    #[must_use]
    pub fn with_similarity_method(mut self, method: SimilarityMethod) -> Self {
        self.similarity_method = method;
        self
    }

    /// Inject explicit stopwords (lowercased automatically).
    #[must_use]
    pub fn with_stopwords<I, S>(mut self, stopwords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.stopwords = stopwords
            .into_iter()
            .map(|s| s.as_ref().to_lowercase())
            .collect();
        self
    }

    /// Set smoothing width (`window_len = smoothing_width + 1`).
    #[must_use]
    pub fn with_smoothing_width(mut self, width: usize) -> Self {
        self.smoothing_width = width;
        self
    }

    /// Set smoothing window shape.
    #[must_use]
    pub fn with_smoothing_window(mut self, window: SmoothingWindow) -> Self {
        self.smoothing_window = window;
        self
    }

    /// Set smoothing round count.
    #[must_use]
    pub fn with_smoothing_rounds(mut self, rounds: usize) -> Self {
        self.smoothing_rounds = rounds;
        self
    }

    /// Set boundary cutoff policy.
    #[must_use]
    pub fn with_cutoff_policy(mut self, policy: CutoffPolicy) -> Self {
        self.cutoff_policy = policy;
        self
    }

    /// Set maximum accepted input character length.
    #[must_use]
    pub fn with_max_text_len(mut self, max_text_len: usize) -> Self {
        self.max_text_len = max_text_len;
        self
    }

    /// Validate configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn validate(&self) -> Result<()> {
        if self.w == 0 {
            return Err(NltkError::invalid_argument(
                "w",
                "TextTiling pseudosentence size `w` must be > 0",
            ));
        }
        if self.k == 0 {
            return Err(NltkError::invalid_argument(
                "k",
                "TextTiling block size `k` must be > 0",
            ));
        }
        if self.max_text_len == 0 {
            return Err(NltkError::invalid_argument(
                "max_text_len",
                "TextTiling max_text_len must be > 0",
            ));
        }
        Ok(())
    }
}

/// Pure-Rust 1D signal smoothing with reflected boundary padding matching SciPy Cookbook / NLTK `smooth`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn smooth(signal: &[f64], window_len: usize, window: SmoothingWindow) -> Result<Vec<f64>> {
    if signal.len() < window_len {
        return Err(NltkError::invalid_argument(
            "window_len",
            format!(
                "input vector length ({}) must be >= window_len ({window_len})",
                signal.len()
            ),
        ));
    }
    if window_len < 3 {
        return Ok(signal.to_vec());
    }

    let n = signal.len();
    // Reflect ends matching:
    // s = r_[2*x[0] - x[window_len:1:-1], x, 2*x[-1] - x[-1:-window_len:-1]]
    let mut s = Vec::with_capacity(n + 2 * (window_len - 1));
    let left_start = window_len.min(n - 1);
    for idx in (2..=left_start).rev() {
        s.push(2.0 * signal[0] - signal[idx]);
    }
    s.extend_from_slice(signal);
    let right_count = window_len - 1;
    for offset in 0..right_count {
        let idx = n - 1 - offset;
        s.push(2.0 * signal[n - 1] - signal[idx]);
    }

    let mut w = Vec::with_capacity(window_len);
    let denom = (window_len - 1) as f64;
    let pi = std::f64::consts::PI;
    for i in 0..window_len {
        let if64 = i as f64;
        let val = match window {
            SmoothingWindow::Flat => 1.0,
            SmoothingWindow::Hanning => 0.5 - 0.5 * (2.0 * pi * if64 / denom).cos(),
            SmoothingWindow::Hamming => 0.54 - 0.46 * (2.0 * pi * if64 / denom).cos(),
            SmoothingWindow::Bartlett => 1.0 - ((if64 - denom / 2.0) / (denom / 2.0)).abs(),
            SmoothingWindow::Blackman => {
                0.42 - 0.5 * (2.0 * pi * if64 / denom).cos()
                    + 0.08 * (4.0 * pi * if64 / denom).cos()
            }
        };
        w.push(val);
    }
    let w_sum: f64 = w.iter().sum();
    if w_sum == 0.0 || !w_sum.is_finite() {
        return Err(NltkError::domain(
            "tokenize",
            "TextTiling smoothing window sum must be non-zero and finite",
        ));
    }
    for coeff in &mut w {
        *coeff /= w_sum;
    }

    // Full convolution followed by mode="same" slice matching numpy.convolve(w, s, mode="same").
    let s_len = s.len();
    let full_len = s_len + window_len - 1;
    let mut full = vec![0.0_f64; full_len];
    for i in 0..s_len {
        for j in 0..window_len {
            full[i + j] += s[i] * w[j];
        }
    }
    let same_start = (window_len - 1) / 2;
    let y = &full[same_start..(same_start + s_len)];

    let trim = window_len - 1;
    if y.len() <= 2 * trim {
        return Ok(signal.to_vec());
    }
    Ok(y[trim..(y.len() - trim)].to_vec())
}

#[derive(Debug, Clone)]
struct TokenSequence {
    wrdindex_list: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
struct TokenTableField {
    ts_occurrences: Vec<(usize, usize)>,
    last_tok_seq: usize,
}

// DD:DQ-118 — Implement Send + Sync TextTilingTokenizer over TokenizerI with 3-tier stateless stopwords.
/// Topic-segmentation tokenizer implementing Marti Hearst's TextTiling (1997) algorithm.
#[derive(Debug, Clone)]
pub struct TextTilingTokenizer {
    config: TextTilingConfig,
    par_break_re: BoundedRegex,
    word_re: BoundedRegex,
}

impl TextTilingTokenizer {
    /// Construct a [`TextTilingTokenizer`] from an explicit [`TextTilingConfig`] (Tier 1).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(config: TextTilingConfig) -> Result<Self> {
        config.validate()?;
        let limits = RedosLimits {
            max_input_len: config.max_text_len.saturating_mul(4).max(1_048_576),
            ..RedosLimits::default()
        };
        // Linear-time DFA engine prevents CWE-1333 ReDoS on whitespace blobs without lookbehind.
        let par_break_re = BoundedRegex::new(
            r"[ \t\r\x0c\x0b]*\n[ \t\r\x0c\x0b]*\n[ \t\r\x0c\x0b]*",
            limits,
        )?;
        let word_re = BoundedRegex::new(r"\w+", limits)?;
        Ok(Self {
            config,
            par_break_re,
            word_re,
        })
    }

    /// Load stopwords for `language` (for example `"english"`) via an explicit [`DataFinder`] (Tier 2).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn load(finder: &DataFinder, language: &str, config: TextTilingConfig) -> Result<Self> {
        let reader = stopwords_with_finder(finder)?;
        let sw = reader.words(Some(&[language]))?;
        Self::new(config.with_stopwords(sw))
    }

    /// Load stopwords for `language` via [`DataFinder::from_env`] (Tier 3).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_env(language: &str, config: TextTilingConfig) -> Result<Self> {
        Self::load(&DataFinder::from_env(), language, config)
    }

    /// Return the active [`TextTilingConfig`].
    #[must_use]
    pub fn config(&self) -> &TextTilingConfig {
        &self.config
    }

    /// Segment `text` and return diagnostic gap, smoothed, depth, and boundary vectors.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tokenize_demo(&self, text: &str) -> Result<TextTilingDemoOutput> {
        let (_segments, demo) = self.run_pipeline(text)?;
        Ok(demo)
    }

    /// Segment `text` into topical sections.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn segment(&self, text: &str) -> Result<Vec<String>> {
        let (segments, _demo) = self.run_pipeline(text)?;
        Ok(segments)
    }

    fn run_pipeline(&self, text: &str) -> Result<(Vec<String>, TextTilingDemoOutput)> {
        let char_len = text.chars().count();
        if char_len > self.config.max_text_len {
            return Err(NltkError::invalid_argument(
                "text",
                format!(
                    "TextTilingTokenizer input length ({char_len}) exceeds max_text_len ({})",
                    self.config.max_text_len
                ),
            ));
        }

        let lowercase_text = text.to_lowercase();
        let paragraph_breaks = self.mark_paragraph_breaks(text)?;

        let nopunct_text: String = lowercase_text
            .chars()
            .filter(|&c| c.is_ascii_lowercase() || matches!(c, '-' | '\'' | ' ' | '\n' | '\t'))
            .collect();
        let nopunct_par_breaks = self.mark_paragraph_breaks(&nopunct_text)?;
        let mut tokseqs = self.divide_to_tokensequences(&nopunct_text)?;

        for ts in &mut tokseqs {
            ts.wrdindex_list
                .retain(|(word, _)| !self.config.stopwords.contains(word));
        }

        let token_table = Self::create_token_table(&tokseqs, &nopunct_par_breaks)?;

        let gap_scores = match self.config.similarity_method {
            SimilarityMethod::BlockComparison => self.block_comparison(&tokseqs, &token_table),
            SimilarityMethod::VocabularyIntroduction => self.vocabulary_introduction(&tokseqs),
        };

        let mut smooth_scores = gap_scores.clone();
        let win_len = self.config.smoothing_width + 1;
        for _ in 0..self.config.smoothing_rounds {
            if smooth_scores.len() >= win_len {
                smooth_scores = smooth(&smooth_scores, win_len, self.config.smoothing_window)?;
            }
        }

        let depth_scores = Self::depth_scores(&smooth_scores);
        let segment_boundaries = self.identify_boundaries(&depth_scores);
        let normalized_boundaries =
            self.normalize_boundaries(text, &segment_boundaries, &paragraph_breaks);

        let char_to_byte: Vec<usize> = text
            .char_indices()
            .map(|(b, _)| b)
            .chain(std::iter::once(text.len()))
            .collect();

        let mut segmented_text = Vec::new();
        let mut prevb = 0usize;
        for b in normalized_boundaries {
            if b == 0 || b > char_len {
                continue;
            }
            if b > prevb {
                segmented_text.push(text[char_to_byte[prevb]..char_to_byte[b]].to_owned());
                prevb = b;
            }
        }
        if prevb < char_len {
            segmented_text.push(text[char_to_byte[prevb]..].to_owned());
        }
        if segmented_text.is_empty() {
            segmented_text.push(text.to_owned());
        }

        Ok((
            segmented_text,
            TextTilingDemoOutput {
                gap_scores,
                smooth_scores,
                depth_scores,
                segment_boundaries,
            },
        ))
    }

    fn mark_paragraph_breaks(&self, text: &str) -> Result<Vec<usize>> {
        // Convert byte start positions to char offsets matching Python str indices.
        let spans = self.par_break_re.find_all(text)?;
        let mut pbreaks = vec![0usize];
        let mut last_break = 0usize;

        let mut byte_pos = 0usize;
        let mut char_pos = 0usize;
        for (start_byte, _) in spans {
            while byte_pos < start_byte {
                if let Some(ch) = text[byte_pos..].chars().next() {
                    byte_pos += ch.len_utf8();
                    char_pos += 1;
                } else {
                    break;
                }
            }
            if char_pos.saturating_sub(last_break) >= MIN_PARAGRAPH_CHARS {
                pbreaks.push(char_pos);
                last_break = char_pos;
            }
        }
        Ok(pbreaks)
    }

    fn divide_to_tokensequences(&self, text: &str) -> Result<Vec<TokenSequence>> {
        let spans = self.word_re.find_all(text)?;
        let mut wrdindex_list = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            wrdindex_list.push((text[start..end].to_owned(), start));
        }
        let w = self.config.w;
        let mut seqs = Vec::new();
        for chunk in wrdindex_list.chunks(w) {
            seqs.push(TokenSequence {
                wrdindex_list: chunk.to_vec(),
            });
        }
        Ok(seqs)
    }

    fn create_token_table(
        token_sequences: &[TokenSequence],
        par_breaks: &[usize],
    ) -> Result<BTreeMap<String, TokenTableField>> {
        if par_breaks.len() < 2 {
            return Err(NltkError::domain(
                "tokenize",
                "no paragraph breaks were found (text too short perhaps?)",
            ));
        }

        let mut token_table: BTreeMap<String, TokenTableField> = BTreeMap::new();
        for (current_tok_seq, ts) in token_sequences.iter().enumerate() {
            for (word, _index) in &ts.wrdindex_list {
                if let Some(field) = token_table.get_mut(word) {
                    if field.last_tok_seq != current_tok_seq {
                        field.last_tok_seq = current_tok_seq;
                        field.ts_occurrences.push((current_tok_seq, 1));
                    } else if let Some(last) = field.ts_occurrences.last_mut() {
                        last.1 += 1;
                    }
                } else {
                    token_table.insert(
                        word.clone(),
                        TokenTableField {
                            ts_occurrences: vec![(current_tok_seq, 1)],
                            last_tok_seq: current_tok_seq,
                        },
                    );
                }
            }
        }
        Ok(token_table)
    }

    fn block_comparison(
        &self,
        tokseqs: &[TokenSequence],
        token_table: &BTreeMap<String, TokenTableField>,
    ) -> Vec<f64> {
        let numgaps = tokseqs.len().saturating_sub(1);
        let mut gap_scores = Vec::with_capacity(numgaps);

        for curr_gap in 0..numgaps {
            let window_size = if curr_gap < self.config.k.saturating_sub(1) {
                curr_gap + 1
            } else if curr_gap > numgaps.saturating_sub(self.config.k) {
                numgaps - curr_gap
            } else {
                self.config.k
            };

            let b1_start = curr_gap + 1 - window_size;
            let b1_end = curr_gap;
            let b2_start = curr_gap + 1;
            let b2_end = curr_gap + window_size;

            let mut dividend = 0.0_f64;
            let mut div_b1 = 0.0_f64;
            let mut div_b2 = 0.0_f64;

            for field in token_table.values() {
                let mut f1 = 0usize;
                let mut f2 = 0usize;
                for &(ts_idx, cnt) in &field.ts_occurrences {
                    if ts_idx >= b1_start && ts_idx <= b1_end {
                        f1 += cnt;
                    }
                    if ts_idx >= b2_start && ts_idx <= b2_end {
                        f2 += cnt;
                    }
                }
                let f1f = f1 as f64;
                let f2f = f2 as f64;
                dividend += f1f * f2f;
                div_b1 += f1f * f1f;
                div_b2 += f2f * f2f;
            }

            let denom = (div_b1 * div_b2).sqrt();
            let score = if denom > 0.0 { dividend / denom } else { 0.0 };
            gap_scores.push(score);
        }
        gap_scores
    }

    fn vocabulary_introduction(&self, tokseqs: &[TokenSequence]) -> Vec<f64> {
        let n = tokseqs.len();
        if n < 2 {
            return Vec::new();
        }
        let sets: Vec<BTreeSet<&str>> = tokseqs
            .iter()
            .map(|ts| ts.wrdindex_list.iter().map(|(w, _)| w.as_str()).collect())
            .collect();
        let norm = (self.config.w * 2) as f64;

        let mut new_left = vec![0usize; n];
        let mut seen_left: BTreeSet<&str> = BTreeSet::new();
        for i in 0..n {
            new_left[i] = sets[i].difference(&seen_left).count();
            for &w in &sets[i] {
                seen_left.insert(w);
            }
        }

        let mut new_right = vec![0usize; n];
        let mut seen_right: BTreeSet<&str> = BTreeSet::new();
        for i in (0..n).rev() {
            new_right[i] = sets[i].difference(&seen_right).count();
            for &w in &sets[i] {
                seen_right.insert(w);
            }
        }

        let mut gap_scores = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            gap_scores.push(((new_left[i] + new_right[i + 1]) as f64) / norm);
        }
        gap_scores
    }

    fn depth_scores(scores: &[f64]) -> Vec<f64> {
        let n = scores.len();
        let mut depth = vec![0.0_f64; n];
        let clip = (n / 10).clamp(2, 5);
        if n <= 2 * clip {
            return depth;
        }
        for index in clip..(n - clip) {
            let gapscore = scores[index];
            let mut lpeak = gapscore;
            for &sc in scores[..=index].iter().rev() {
                if sc >= lpeak {
                    lpeak = sc;
                } else {
                    break;
                }
            }
            let mut rpeak = gapscore;
            for &sc in &scores[index..] {
                if sc >= rpeak {
                    rpeak = sc;
                } else {
                    break;
                }
            }
            depth[index] = lpeak + rpeak - 2.0 * gapscore;
        }
        depth
    }

    fn identify_boundaries(&self, depth_scores: &[f64]) -> Vec<u8> {
        let n = depth_scores.len();
        let mut boundaries = vec![0u8; n];
        if n == 0 {
            return boundaries;
        }
        let avg = depth_scores.iter().sum::<f64>() / (n as f64);
        let var = depth_scores
            .iter()
            .map(|&x| (x - avg) * (x - avg))
            .sum::<f64>()
            / (n as f64);
        let stdev = var.sqrt();

        let cutoff = match self.config.cutoff_policy {
            CutoffPolicy::Liberal => avg - stdev,
            CutoffPolicy::Conservative => avg - stdev / 2.0,
        };

        let mut depth_tuples: Vec<(f64, usize)> = depth_scores
            .iter()
            .copied()
            .enumerate()
            .map(|(idx, sc)| (sc, idx))
            .collect();
        depth_tuples.sort_by(|(sa, ia), (sb, ib)| sb.total_cmp(sa).then_with(|| ib.cmp(ia)));
        let hp: Vec<(f64, usize)> = depth_tuples
            .into_iter()
            .filter(|&(sc, _)| sc > cutoff)
            .collect();

        for &(_, idx1) in &hp {
            boundaries[idx1] = 1;
            for &(_, idx2) in &hp {
                if idx1 != idx2 && idx1.abs_diff(idx2) < 4 && boundaries[idx2] == 1 {
                    boundaries[idx1] = 0;
                }
            }
        }
        boundaries
    }

    fn normalize_boundaries(
        &self,
        text: &str,
        boundaries: &[u8],
        paragraph_breaks: &[usize],
    ) -> Vec<usize> {
        let text_len = text.chars().count();
        let mut norm_boundaries = Vec::new();
        let mut char_count = 0usize;
        let mut word_count = 0usize;
        let mut gaps_seen = 0usize;
        let mut seen_word = false;

        for ch in text.chars() {
            char_count += 1;
            if matches!(ch, ' ' | '\t' | '\n') && seen_word {
                seen_word = false;
                word_count += 1;
            }
            if !matches!(ch, ' ' | '\t' | '\n') && !seen_word {
                seen_word = true;
            }
            if gaps_seen < boundaries.len()
                && word_count > (gaps_seen * self.config.w).max(self.config.w)
            {
                if boundaries[gaps_seen] == 1 {
                    let mut best_fit = text_len;
                    let mut best_br = 0usize;
                    for &br in paragraph_breaks {
                        let dist = br.abs_diff(char_count);
                        if best_fit > dist {
                            best_fit = dist;
                            best_br = br;
                        } else {
                            break;
                        }
                    }
                    if !norm_boundaries.contains(&best_br) {
                        norm_boundaries.push(best_br);
                    }
                }
                gaps_seen += 1;
            }
        }
        norm_boundaries
    }
}

impl TokenizerI for TextTilingTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.segment(text)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let segments = self.segment(text)?;
        let mut spans = Vec::with_capacity(segments.len());
        let mut offset = 0usize;
        for seg in segments {
            let end = offset + seg.len();
            spans.push((offset, end));
            offset = end;
        }
        Ok(spans)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn synthetic_two_topic_document() -> String {
        let topic_a = "quantum mechanics photons electrons wave function interference superposition entanglement particles energy orbitals spectroscopy atoms laser beams.\n\n";
        let topic_b = "medieval agriculture harvest wheat barley ploughman feudal manor village irrigation windmill grain livestock pastures farming seasons.\n\n";
        format!(
            "{}{}{}{}{}{}{}{}",
            topic_a, topic_a, topic_a, topic_a, topic_b, topic_b, topic_b, topic_b
        )
    }

    #[test]
    fn texttiling_block_and_vocab_intro_cover_full_text_and_guard_redos() {
        let doc = synthetic_two_topic_document();
        let cfg = TextTilingConfig::new()
            .with_w(10)
            .with_k(4)
            .with_stopwords(["the", "and", "of"]);
        let tt = TextTilingTokenizer::new(cfg.clone()).unwrap();
        let segs = tt.tokenize(&doc).unwrap();
        assert!(!segs.is_empty());
        assert_eq!(segs.concat(), doc);
        let demo = tt.tokenize_demo(&doc).unwrap();
        assert!(!demo.gap_scores.is_empty());
        assert!(demo.gap_scores.iter().all(|&s| (0.0..=1.0001).contains(&s)));

        // VocabularyIntroduction mode.
        let tt_vi = TextTilingTokenizer::new(
            cfg.with_similarity_method(SimilarityMethod::VocabularyIntroduction),
        )
        .unwrap();
        let vi_segs = tt_vi.tokenize(&doc).unwrap();
        assert_eq!(vi_segs.concat(), doc);

        // CWE-1333 whitespace blob finishes linearly and returns Domain error (no paragraph breaks).
        let blob = " \t".repeat(10_000);
        assert!(matches!(
            tt.tokenize(&blob),
            Err(NltkError::Domain { module, .. }) if module == "tokenize"
        ));
    }

    #[test]
    fn texttiling_live_stopwords_when_archive_present() {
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
        if finder.find("corpora/stopwords/english").is_err() {
            return;
        }
        let tt = TextTilingTokenizer::load(
            &finder,
            "english",
            TextTilingConfig::new().with_w(10).with_k(4),
        )
        .unwrap();
        assert_eq!(tt.config().stopwords.len(), 198);
        let doc = synthetic_two_topic_document();
        let segs = tt.tokenize(&doc).unwrap();
        assert_eq!(segs.concat(), doc);
    }
}
