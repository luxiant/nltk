//! RSLP Portuguese stemmer (Orengo & Huyck, 2001) with strict UTF-8 rule parsing
//! and `DataFinder` SafeRoot/`.zip` auto-fallback loading.

use std::collections::BTreeSet;

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};

use super::{DEFAULT_MAX_STEM_TOKEN_LEN, StemmerI, check_stem_token_len};

const RSLP_STEP_FILES: [&str; 7] = [
    "stemmers/rslp/step0.pt",
    "stemmers/rslp/step1.pt",
    "stemmers/rslp/step2.pt",
    "stemmers/rslp/step3.pt",
    "stemmers/rslp/step4.pt",
    "stemmers/rslp/step5.pt",
    "stemmers/rslp/step6.pt",
];

#[derive(Debug, Clone)]
struct RslpRule {
    suffix: Vec<char>,
    min_stem_len: usize,
    replacement: Vec<char>,
    exceptions: BTreeSet<String>,
}

/// Pure-Rust RSLP Portuguese stemmer loaded from 7 step rule tables.
// DD:DQ-62 — Pure-Rust RSLPStemmer with from_rules and DataFinder::load integration.
#[derive(Debug, Clone)]
pub struct RSLPStemmer {
    steps: [Vec<RslpRule>; 7],
    max_token_len: usize,
}

impl RSLPStemmer {
    /// Parse an `RSLPStemmer` directly from the 7 UTF-8 step rule strings (`step0.pt`..`step6.pt`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    // DD:DQ-60 — Report malformed RSLP rules as NltkError::Domain { module: "stem", .. }.
    pub fn from_rules(step_texts: [&str; 7]) -> Result<Self> {
        let mut parsed_vec = Vec::with_capacity(7);
        for (idx, text) in step_texts.iter().enumerate() {
            parsed_vec.push(parse_step_rules(text, idx)?);
        }
        let steps: [Vec<RslpRule>; 7] = parsed_vec
            .try_into()
            .map_err(|_| NltkError::domain("stem", "expected exactly 7 RSLP rule steps"))?;
        Ok(Self {
            steps,
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        })
    }

    /// Load `stemmers/rslp/step0.pt` through `step6.pt` via `DataFinder`
    /// (honoring `SafeRoot` containment and `.zip` auto-fallback).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] or [`NltkError::Domain`] when malformed encoded or
    /// textual formats or domain or algorithmic constraints occur, or propagates underlying
    /// [`NltkError`] failures.
    // DD:DQ-62 — Integrate RSLPStemmer::load with layer-0 DataFinder SafeRoot and .zip fallback.
    pub fn load(finder: &DataFinder) -> Result<Self> {
        let mut loaded = Vec::with_capacity(7);
        for resource in RSLP_STEP_FILES {
            let bytes = finder.load_bytes(resource)?;
            let text = String::from_utf8(bytes).map_err(|err| {
                NltkError::serialization(
                    "utf-8",
                    format!("invalid UTF-8 in RSLP rule resource '{resource}': {err}"),
                )
            })?;
            loaded.push(text);
        }
        let refs: [&str; 7] = [
            &loaded[0], &loaded[1], &loaded[2], &loaded[3], &loaded[4], &loaded[5], &loaded[6],
        ];
        Self::from_rules(refs)
    }

    /// Override the maximum accepted token length in Unicode scalar values.
    #[must_use]
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self
    }

    fn apply_step(&self, chars: Vec<char>, step_index: usize) -> Vec<char> {
        let rules = &self.steps[step_index];
        let mut word_str: Option<String> = None;
        for rule in rules {
            let suf_len = rule.suffix.len();
            if suf_len == 0 || chars.len() < suf_len + rule.min_stem_len {
                continue;
            }
            if chars[chars.len() - suf_len..] == rule.suffix[..] {
                if !rule.exceptions.is_empty() {
                    let s = word_str.get_or_insert_with(|| chars.iter().collect());
                    if rule.exceptions.contains(s.as_str()) {
                        continue;
                    }
                }
                let mut out = Vec::with_capacity(chars.len() - suf_len + rule.replacement.len());
                out.extend_from_slice(&chars[..chars.len() - suf_len]);
                out.extend_from_slice(&rule.replacement);
                return out;
            }
        }
        chars
    }
}

fn unquote_field(field: &str, step_index: usize, line_no: usize) -> Result<&str> {
    if field.len() < 2 || !field.starts_with('"') || !field.ends_with('"') {
        return Err(NltkError::domain(
            "stem",
            format!(
                "RSLP step{step_index} line {line_no}: expected double-quoted field, got '{field}'"
            ),
        ));
    }
    Ok(&field[1..field.len() - 1])
}

fn parse_step_rules(text: &str, step_index: usize) -> Result<Vec<RslpRule>> {
    let mut rules = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Upstream compatibility: collapse double tabs before splitting into 4 fields.
        let normalized = line.replace("\t\t", "\t");
        let tokens: Vec<&str> = normalized.split('\t').collect();
        if tokens.len() < 4 {
            return Err(NltkError::domain(
                "stem",
                format!(
                    "RSLP step{step_index} line {line_no}: expected 4 tab-separated columns, found {}",
                    tokens.len()
                ),
            ));
        }

        let suffix = unquote_field(tokens[0], step_index, line_no)?;
        let min_stem_len: usize = tokens[1].parse().map_err(|err| {
            NltkError::domain(
                "stem",
                format!(
                    "RSLP step{step_index} line {line_no}: invalid minimum stem length '{}': {err}",
                    tokens[1]
                ),
            )
        })?;
        let replacement = unquote_field(tokens[2], step_index, line_no)?;

        let mut exceptions = BTreeSet::new();
        let exc_col = tokens[3].trim();
        if exc_col != "*" && !exc_col.is_empty() {
            for item in exc_col.split(',') {
                let trimmed = item.trim();
                if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
                    exceptions.insert(trimmed[1..trimmed.len() - 1].to_owned());
                } else if !trimmed.is_empty() && trimmed != "*" {
                    exceptions.insert(trimmed.to_owned());
                }
            }
        }

        rules.push(RslpRule {
            suffix: suffix.chars().collect(),
            min_stem_len,
            replacement: replacement.chars().collect(),
            exceptions,
        });
    }
    Ok(rules)
}

impl StemmerI for RSLPStemmer {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "RSLPStemmer")?;
        if word.is_empty() {
            return Ok(String::new());
        }

        let mut chars: Vec<char> = word.to_lowercase().chars().collect();
        if chars.last() == Some(&'s') {
            chars = self.apply_step(chars, 0);
        }
        if chars.last() == Some(&'a') {
            chars = self.apply_step(chars, 1);
        }
        // Upstream order: augmentative (step 3) before adverb (step 2).
        chars = self.apply_step(chars, 3);
        chars = self.apply_step(chars, 2);

        let before_noun = chars.clone();
        chars = self.apply_step(chars, 4);
        if chars == before_noun {
            let before_verb = chars.clone();
            chars = self.apply_step(chars, 5);
            if chars == before_verb {
                chars = self.apply_step(chars, 6);
            }
        }

        Ok(chars.into_iter().collect())
    }
}
