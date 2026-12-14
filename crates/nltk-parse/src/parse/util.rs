//! Stateless parser loading (`load_parser`, `load_parser_with_finder`, `LoadedParser`),
//! test-suite extraction (`extract_test_sentences`), and CoNLL sentence conversion
//! (`taggedsent_to_conll`, `taggedsents_to_conll`).

use nltk_resf_core::grammar::{CfgDecoder, FeatureGrammarDecoder, PcfgDecoder};
use nltk_resf_core::tree::Tree;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::limits::ParseLimits;
use crate::parse::api::{ParserI, ProbabilisticParserI};
use crate::parse::chart::{ChartParser, ChartStrategy};
use crate::parse::featurechart::{
    FeatureEarleyChartParser, FeatureParserI, FeatureTree, feature_tree_to_string_tree,
};
use crate::parse::pchart::InsideChartParser;

/// Default comment prefix characters recognized by [`extract_test_sentences`] (`"#%;"`).
pub const DEFAULT_TEST_COMMENT_CHARS: &str = "#%;";

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

// DD:DQ-16 — Mark extensible LoadedParser enum #[non_exhaustive].
// DD:DQ-126 — Statically type load_parser return value across CFG and PCFG grammars.
// DD:DQ-131 — Extend LoadedParser with Fcfg(FeatureEarleyChartParser) for stateless .fcfg loading.
/// Parser loaded from a `.cfg`, `.pcfg`, or `.fcfg` grammar resource via
/// [`load_parser_with_finder`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LoadedParser {
    /// Context-free grammar chart parser loaded from a `.cfg` resource.
    Cfg(ChartParser),
    /// Probabilistic context-free grammar chart parser loaded from a `.pcfg` resource.
    Pcfg(InsideChartParser),
    /// Feature-based grammar Earley chart parser loaded from a `.fcfg` resource.
    Fcfg(FeatureEarleyChartParser),
}

impl LoadedParser {
    /// Parse `tokens` with the underlying parser, returning unweighted string-labeled [`Tree`]s.
    ///
    /// For [`LoadedParser::Fcfg`], each [`FeatureTree`] is converted via
    /// [`feature_tree_to_string_tree`]. Use [`LoadedParser::parse_features`] to preserve
    /// [`nltk_resf_core::featstruct::FeatStruct`] and `SEM` logic labels losslessly.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        match self {
            Self::Cfg(parser) => parser.parse(tokens),
            Self::Pcfg(parser) => Ok(parser
                .parse(tokens)?
                .into_iter()
                .map(|pt| pt.into_tree())
                .collect()),
            Self::Fcfg(parser) => Ok(parser
                .parse(tokens)?
                .iter()
                .map(feature_tree_to_string_tree)
                .collect()),
        }
    }

    /// Parse `tokens` and return lossless [`FeatureTree`] derivations for [`LoadedParser::Fcfg`].
    ///
    /// Returns [`NltkError::Domain`] when invoked on a non-feature (`Cfg` or `Pcfg`) parser.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn parse_features(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
        match self {
            Self::Fcfg(parser) => parser.parse(tokens),
            Self::Cfg(_) | Self::Pcfg(_) => Err(parse_err(
                "parse_features requires a feature-grammar parser loaded from `.fcfg`",
            )),
        }
    }
}

// DD:DQ-126 — Stateless DataFinder-backed load_parser_with_finder rejecting pickle resources.
// DD:rej:pickle-deserialization — Reject .pickle/.pkl grammar URLs before I/O.
/// Load a `.cfg` or `.pcfg` grammar through `finder` and build a [`LoadedParser`] using
/// default `beam_size = 0` and [`ParseLimits::default`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
/// out-of-range arguments or security or resource-bound policies occur.
pub fn load_parser_with_finder(finder: &DataFinder, resource_url: &str) -> Result<LoadedParser> {
    load_parser_with_options(finder, resource_url, 0, ParseLimits::default())
}

/// Load a `.cfg` or `.pcfg` grammar through `finder` with explicit `beam_size` (used for `.pcfg`)
/// and [`ParseLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
/// out-of-range arguments or security or resource-bound policies occur, or propagates underlying
/// [`NltkError`] failures.
pub fn load_parser_with_options(
    finder: &DataFinder,
    resource_url: &str,
    beam_size: usize,
    limits: ParseLimits,
) -> Result<LoadedParser> {
    limits.validate()?;
    let lower = resource_url.trim().to_ascii_lowercase();
    let effective = lower.strip_suffix(".gz").unwrap_or(&lower);
    let ext = effective.rsplit_once('.').map(|(_, ext)| ext);

    match ext {
        Some("pickle" | "pkl") => Err(NltkError::security_violation(
            SecurityErrorKind::UnsafeDeserialization,
            format!("refusing unsafe pickle parser resource `{resource_url}`"),
        )),
        Some("cfg") => {
            let grammar = finder.load_with(resource_url, &CfgDecoder::default())?;
            let parser = ChartParser::with_strategy(
                grammar,
                ChartStrategy::bottom_up_left_corner(),
                limits,
            )?;
            Ok(LoadedParser::Cfg(parser))
        }
        Some("pcfg") => {
            let grammar = finder.load_with(resource_url, &PcfgDecoder::default())?;
            let parser = InsideChartParser::with_options(grammar, beam_size, limits)?;
            Ok(LoadedParser::Pcfg(parser))
        }
        Some("fcfg") => {
            let grammar = finder.load_with(resource_url, &FeatureGrammarDecoder::default())?;
            let parser = FeatureEarleyChartParser::with_limits(grammar, limits)?;
            Ok(LoadedParser::Fcfg(parser))
        }
        Some(other) => Err(NltkError::invalid_argument(
            "resource_url",
            format!(
                "unsupported grammar format `.{other}` in `{resource_url}`; expected `.cfg`, `.pcfg`, or `.fcfg`"
            ),
        )),
        None => Err(NltkError::invalid_argument(
            "resource_url",
            format!("could not determine grammar extension from `{resource_url}`"),
        )),
    }
}

/// Convenience wrapper for [`load_parser_with_finder`] using [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
/// out-of-range arguments or security or resource-bound policies occur.
pub fn load_parser(resource_url: &str) -> Result<LoadedParser> {
    load_parser_with_finder(&DataFinder::from_env(), resource_url)
}

// DD:DQ-16 — Mark extensible ExpectedParseResult enum #[non_exhaustive].
/// Expected outcome parsed from a prefixed line in [`extract_test_sentences`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExpectedParseResult {
    /// Expected grammaticality (`True`/`False`).
    Grammatical(bool),
    /// Expected exact number of parse trees.
    Count(usize),
}

// DD:DQ-126 — Parse NLTK grammar test suite lines with optional bool/int result prefixes.
/// Parse a multiline grammar test-suite string into `(tokens, expected_result)` pairs.
///
/// Blank lines and lines starting with any character in `comment_chars` (default `"#%;"`) are
/// skipped. Lines of the form `True: the dog runs`, `False: dog the`, or `2: I saw the man`
/// decode their prefix into [`ExpectedParseResult`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn extract_test_sentences(
    input: &str,
    comment_chars: &str,
) -> Result<Vec<(Vec<String>, Option<ExpectedParseResult>)>> {
    let mut sentences = Vec::new();
    for (lineno, line) in input.lines().enumerate() {
        if line.is_empty()
            || line
                .chars()
                .next()
                .is_some_and(|ch| comment_chars.contains(ch))
        {
            continue;
        }
        let (expected, body) = if let Some((prefix, rest)) = line.split_once(':') {
            let result = match prefix {
                "True" | "true" => ExpectedParseResult::Grammatical(true),
                "False" | "false" => ExpectedParseResult::Grammatical(false),
                other => {
                    let count = other.trim().parse::<usize>().map_err(|err| {
                        parse_err(format!(
                            "invalid test-sentence expectation `{other}` on line {}: {err}",
                            lineno + 1
                        ))
                    })?;
                    ExpectedParseResult::Count(count)
                }
            };
            (Some(result), rest)
        } else {
            (None, line)
        };

        let tokens: Vec<String> = body.split_whitespace().map(ToOwned::to_owned).collect();
        if tokens.is_empty() {
            continue;
        }
        sentences.push((tokens, expected));
    }
    Ok(sentences)
}

/// Reject tab, NUL, ASCII control chars, and all Unicode line breaks (CWE-93).
fn has_line_unsafe_char(value: &str) -> bool {
    value.chars().any(|ch| {
        ch == '\t'
            || ch == '\n'
            || ch == '\r'
            || ch == '\0'
            || ch.is_control()
            || matches!(
                ch,
                '\u{000B}'
                    | '\u{000C}'
                    | '\u{001C}'
                    | '\u{001D}'
                    | '\u{001E}'
                    | '\u{0085}'
                    | '\u{2028}'
                    | '\u{2029}'
            )
    })
}

// DD:F-3 — Reject CWE-93 delimiter/line-break/control characters in CoNLL output fields.
// DD:DQ-126 — Convert a POS-tagged sentence into 10-column CoNLL lines matching upstream NLTK.
/// Convert a single POS-tagged sentence into 10-column CoNLL lines (`"i\tword\t_\ttag\ttag\t_\t0\ta\t_\t_\n"`).
///
/// Rejects tabs, newlines, NUL bytes, Unicode line separators, and control characters (CWE-93).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn taggedsent_to_conll(sentence: &[(String, String)]) -> Result<Vec<String>> {
    let mut lines = Vec::with_capacity(sentence.len());
    for (idx, (word, tag)) in sentence.iter().enumerate() {
        if has_line_unsafe_char(word) || has_line_unsafe_char(tag) {
            return Err(NltkError::invalid_argument(
                "sentence",
                format!(
                    "CoNLL word/tag fields at token {} cannot contain tab, newline, NUL, or control characters",
                    idx + 1
                ),
            ));
        }
        lines.push(format!(
            "{}\t{word}\t_\t{tag}\t{tag}\t_\t0\ta\t_\t_\n",
            idx + 1
        ));
    }
    Ok(lines)
}

// DD:F-3 — Enforce CWE-93 line-safety across multi-sentence CoNLL streams.
/// Convert multiple POS-tagged sentences into CoNLL lines separated by `"\n\n"`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn taggedsents_to_conll(sentences: &[&[(String, String)]]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for &sent in sentences {
        out.extend(taggedsent_to_conll(sent)?);
        out.push("\n\n".to_owned());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn load_parser_supports_cfg_pcfg_and_rejects_pickle() {
        let dir =
            std::env::temp_dir().join(format!("nltk_parse_load_parser_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("grammars")).unwrap();
        fs::write(
            dir.join("grammars/test.cfg"),
            "S -> NP VP\nNP -> 'I'\nVP -> 'run'\n",
        )
        .unwrap();
        fs::write(
            dir.join("grammars/test.pcfg"),
            "S -> NP VP [1.0]\nNP -> 'I' [1.0]\nVP -> 'run' [1.0]\n",
        )
        .unwrap();
        fs::write(
            dir.join("grammars/test.fcfg"),
            "% start S\nS[SEM=<?vp(?subj)>] -> NP[SEM=?subj] VP[SEM=?vp]\nNP[SEM=<cyril>] -> 'Cyril'\nVP[SEM=<\\x.bark(x)>] -> 'barks'\n",
        )
        .unwrap();

        let finder = DataFinder::new(vec![dir.clone()]);
        let cfg_p = load_parser_with_finder(&finder, "grammars/test.cfg").unwrap();
        assert!(matches!(cfg_p, LoadedParser::Cfg(_)));
        assert_eq!(cfg_p.parse(&["I", "run"]).unwrap().len(), 1);
        assert!(cfg_p.parse_features(&["I", "run"]).is_err());

        let pcfg_p = load_parser_with_finder(&finder, "grammars/test.pcfg").unwrap();
        assert!(matches!(pcfg_p, LoadedParser::Pcfg(_)));
        assert_eq!(pcfg_p.parse(&["I", "run"]).unwrap().len(), 1);

        let fcfg_p = load_parser_with_finder(&finder, "grammars/test.fcfg").unwrap();
        assert!(matches!(fcfg_p, LoadedParser::Fcfg(_)));
        assert_eq!(fcfg_p.parse(&["Cyril", "barks"]).unwrap().len(), 1);
        assert_eq!(fcfg_p.parse_features(&["Cyril", "barks"]).unwrap().len(), 1);

        let err = load_parser_with_finder(&finder, "grammars/bad.pickle").unwrap_err();
        assert!(matches!(
            err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeDeserialization,
                ..
            }
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_test_sentences_and_conll_cwe93_guard() {
        let suite = "\
# comment
% another comment
True: I run
False: run I
2: I saw the man with a telescope
plain sentence
";
        let parsed = extract_test_sentences(suite, DEFAULT_TEST_COMMENT_CHARS).unwrap();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].1, Some(ExpectedParseResult::Grammatical(true)));
        assert_eq!(parsed[1].1, Some(ExpectedParseResult::Grammatical(false)));
        assert_eq!(parsed[2].1, Some(ExpectedParseResult::Count(2)));
        assert_eq!(parsed[3].1, None);

        let sent = vec![
            ("This".to_owned(), "DT".to_owned()),
            ("is".to_owned(), "VBZ".to_owned()),
        ];
        let lines = taggedsent_to_conll(&sent).unwrap();
        assert_eq!(lines[0], "1\tThis\t_\tDT\tDT\t_\t0\ta\t_\t_\n");
        assert_eq!(lines[1], "2\tis\t_\tVBZ\tVBZ\t_\t0\ta\t_\t_\n");

        // CWE-93 injection attempts rejected.
        for bad in [
            ("bad\tword", "NN"),
            ("bad\nword", "NN"),
            ("bad\0word", "NN"),
            ("ok", "NN\r"),
            ("ok", "NN\u{2028}"),
        ] {
            let s = vec![(bad.0.to_owned(), bad.1.to_owned())];
            assert!(matches!(
                taggedsent_to_conll(&s),
                Err(NltkError::InvalidArgument { .. })
            ));
        }
    }
}
