//! Batch parsing, semantic extraction, and model evaluation utilities connecting
//! `nltk-parse` feature parsers to `nltk-semantics` models.

use std::path::Path;

use nltk_resf_core::featstruct::{FeatKey, FeatValue};
use nltk_resf_core::grammar::FeatureGrammar;
use nltk_resf_core::logic::Expression;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::pathsec::SafeRoot;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_parse::parse::featurechart::{FeatureEarleyChartParser, FeatureParserI, FeatureTree};
use nltk_resf_parse::parse::util::{LoadedParser, load_parser_with_finder};

use crate::sem::evaluate::{Assignment, EvalValue, Model};

// DD:DQ-139 — Enforce SafeRoot / DataFinder sandboxing for sentence file reads.
// DD:DQ-141 — Implement stateless 3-tier parse_sents*, interpret_sents*, evaluate_sents*, root_semrep, and read_sents*.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Extract the semantic [`Expression`] stored under `semkey` (default `"SEM"`) at the root of `tree`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn root_semrep(tree: &FeatureTree, semkey: &str) -> Result<Expression> {
    let root = tree.label();
    match root.get(&FeatKey::name(semkey)) {
        Some(FeatValue::Expression(expr)) => Ok(expr.clone()),
        Some(other) => Err(sem_err(format!(
            "root feature '{semkey}' is not a logical Expression (found {other:?})"
        ))),
        None => Err(sem_err(format!(
            "tree root has no specification for feature '{semkey}'"
        ))),
    }
}

/// Parse non-empty, non-comment (`#`) sentences from a text buffer.
pub fn read_sents_str(content: &str) -> Vec<String> {
    content
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(ToString::to_string)
        .collect()
}

/// Read sentences from a path confined within a [`SafeRoot`] sandbox (GHSA-8mgp-746c-j5xp).
///
/// # Errors
///
/// Returns [`NltkError::Io`] when filesystem or stream I/O failures occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn read_sents_from_root(root: &SafeRoot, rel_path: impl AsRef<Path>) -> Result<Vec<String>> {
    let safe_path = root.resolve(rel_path)?;
    let content = std::fs::read_to_string(safe_path.as_path()).map_err(|err| {
        NltkError::io(
            format!("reading sentences from {}", safe_path.as_path().display()),
            err,
        )
    })?;
    Ok(read_sents_str(&content))
}

/// Read sentences from a resource resolved via an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn read_sents_with_finder(finder: &DataFinder, resource_url: &str) -> Result<Vec<String>> {
    let content = finder.load_text(resource_url)?;
    Ok(read_sents_str(&content))
}

/// Parse `inputs` into feature parse trees using a pre-constructed [`FeatureParserI`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn parse_sents_with<P: FeatureParserI + ?Sized>(
    inputs: &[&str],
    parser: &P,
) -> Result<Vec<Vec<FeatureTree>>> {
    let mut all = Vec::with_capacity(inputs.len());
    for sent in inputs {
        let tokens: Vec<&str> = sent.split_whitespace().collect();
        all.push(parser.parse(&tokens)?);
    }
    Ok(all)
}

/// Parse `inputs` into feature parse trees directly from a [`FeatureGrammar`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn parse_sents_with_grammar(
    inputs: &[&str],
    grammar: FeatureGrammar,
) -> Result<Vec<Vec<FeatureTree>>> {
    let parser = FeatureEarleyChartParser::new(grammar);
    parse_sents_with(inputs, &parser)
}

/// Parse `inputs` into feature parse trees by loading a `.fcfg` resource via `finder`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn parse_sents_with_finder(
    inputs: &[&str],
    grammar_resource: &str,
    finder: &DataFinder,
) -> Result<Vec<Vec<FeatureTree>>> {
    let loaded = load_parser_with_finder(finder, grammar_resource)?;
    match loaded {
        LoadedParser::Fcfg(parser) => parse_sents_with(inputs, &parser),
        _ => Err(sem_err(format!(
            "resource '{grammar_resource}' is not a feature grammar (.fcfg)"
        ))),
    }
}

/// Parse `inputs` using a `.fcfg` resource resolved via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn parse_sents(inputs: &[&str], grammar_resource: &str) -> Result<Vec<Vec<FeatureTree>>> {
    let finder = DataFinder::from_env();
    parse_sents_with_finder(inputs, grammar_resource, &finder)
}

/// Parse `inputs` and extract `(FeatureTree, Expression)` pairs using `parser` and `semkey`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn interpret_sents_with<P: FeatureParserI + ?Sized>(
    inputs: &[&str],
    parser: &P,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression)>>> {
    let parsed_sents = parse_sents_with(inputs, parser)?;
    let mut out = Vec::with_capacity(parsed_sents.len());
    for trees in parsed_sents {
        let mut pairs = Vec::with_capacity(trees.len());
        for tree in trees {
            let semrep = root_semrep(&tree, semkey)?;
            pairs.push((tree, semrep));
        }
        out.push(pairs);
    }
    Ok(out)
}

/// Parse `inputs` and extract `(FeatureTree, Expression)` pairs using a [`FeatureGrammar`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn interpret_sents_with_grammar(
    inputs: &[&str],
    grammar: FeatureGrammar,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression)>>> {
    let parser = FeatureEarleyChartParser::new(grammar);
    interpret_sents_with(inputs, &parser, semkey)
}

/// Parse `inputs` and extract `(FeatureTree, Expression)` pairs via an explicit [`DataFinder`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn interpret_sents_with_finder(
    inputs: &[&str],
    grammar_resource: &str,
    finder: &DataFinder,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression)>>> {
    let loaded = load_parser_with_finder(finder, grammar_resource)?;
    match loaded {
        LoadedParser::Fcfg(parser) => interpret_sents_with(inputs, &parser, semkey),
        _ => Err(sem_err(format!(
            "resource '{grammar_resource}' is not a feature grammar (.fcfg)"
        ))),
    }
}

/// Parse `inputs` and extract `(FeatureTree, Expression)` pairs via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn interpret_sents(
    inputs: &[&str],
    grammar_resource: &str,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression)>>> {
    let finder = DataFinder::from_env();
    interpret_sents_with_finder(inputs, grammar_resource, &finder, semkey)
}

/// Parse, interpret, and evaluate `inputs` against `model` and `assignment` using `parser`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn evaluate_sents_with<P: FeatureParserI + ?Sized>(
    inputs: &[&str],
    parser: &P,
    model: &Model,
    assignment: &Assignment,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression, EvalValue)>>> {
    let interpretations = interpret_sents_with(inputs, parser, semkey)?;
    let mut out = Vec::with_capacity(interpretations.len());
    for sent_interps in interpretations {
        let mut triples = Vec::with_capacity(sent_interps.len());
        for (tree, semrep) in sent_interps {
            let value = model.satisfy(&semrep, assignment)?;
            triples.push((tree, semrep, value));
        }
        out.push(triples);
    }
    Ok(out)
}

/// Parse, interpret, and evaluate `inputs` against `model` and `assignment` using `grammar`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn evaluate_sents_with_grammar(
    inputs: &[&str],
    grammar: FeatureGrammar,
    model: &Model,
    assignment: &Assignment,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression, EvalValue)>>> {
    let parser = FeatureEarleyChartParser::new(grammar);
    evaluate_sents_with(inputs, &parser, model, assignment, semkey)
}

/// Parse, interpret, and evaluate `inputs` by loading a `.fcfg` resource via `finder`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn evaluate_sents_with_finder(
    inputs: &[&str],
    grammar_resource: &str,
    finder: &DataFinder,
    model: &Model,
    assignment: &Assignment,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression, EvalValue)>>> {
    let loaded = load_parser_with_finder(finder, grammar_resource)?;
    match loaded {
        LoadedParser::Fcfg(parser) => {
            evaluate_sents_with(inputs, &parser, model, assignment, semkey)
        }
        _ => Err(sem_err(format!(
            "resource '{grammar_resource}' is not a feature grammar (.fcfg)"
        ))),
    }
}

/// Parse, interpret, and evaluate `inputs` via [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn evaluate_sents(
    inputs: &[&str],
    grammar_resource: &str,
    model: &Model,
    assignment: &Assignment,
    semkey: &str,
) -> Result<Vec<Vec<(FeatureTree, Expression, EvalValue)>>> {
    let finder = DataFinder::from_env();
    evaluate_sents_with_finder(inputs, grammar_resource, &finder, model, assignment, semkey)
}
