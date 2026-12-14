//! Stateless, side-effect-free discourse consistency and informativeness checking
//! (`DiscourseTester`, `ReadingCommand`, `CfgReadingCommand`, `DrtGlueReadingCommand`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use nltk_resf_core::dependency::DependencyGraph;
use nltk_resf_core::grammar::FeatureGrammar;
use nltk_resf_core::logic::Expression;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_parse::parse::featurechart::{FeatureEarleyChartParser, FeatureParserI};
use nltk_resf_parse::parse::util::{LoadedParser, load_parser_with_finder};

use crate::inference::api::{ModelBuilder, Prover};
use crate::sem::drt::{DrtExpression, resolve_anaphora};
use crate::sem::glue::DrtGlue;
use crate::sem::util::root_semrep;

// DD:DQ-139 — Enforce deterministic BTreeMap thread ordering and pure Result propagation.
// DD:DQ-147 — Implement DiscourseTester, ReadingCommand, CfgReadingCommand, and DrtGlueReadingCommand without Prover9/Mace4 (O-1).

fn inf_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("inference", msg)
}

/// Semantic reading produced by a [`ReadingCommand`]: either FOL or DRT.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Reading {
    /// First-order logic reading.
    Fol(Expression),
    /// Discourse Representation Theory reading.
    Drt(DrtExpression),
}

impl Reading {
    /// Simplify this reading (beta reduction / DRS merge).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn simplify(&self) -> Result<Self> {
        match self {
            Self::Fol(expr) => Ok(Self::Fol(expr.simplify()?)),
            Self::Drt(expr) => Ok(Self::Drt(expr.simplify()?)),
        }
    }
}

impl fmt::Display for Reading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fol(expr) => write!(f, "{expr}"),
            Self::Drt(expr) => write!(f, "{expr}"),
        }
    }
}

/// Thread-safe strategy translating discourse sentences into semantic readings and FOL formulas.
pub trait ReadingCommand: Send + Sync {
    /// Parse a single `sentence` into all candidate semantic [`Reading`]s.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn parse_to_readings(&self, sentence: &str) -> Result<Vec<Reading>>;

    /// Process a sequence of readings forming one discourse thread (e.g. anaphora resolution).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    fn process_thread(&self, sentence_readings: &[Reading]) -> Result<Vec<Reading>> {
        Ok(sentence_readings.to_vec())
    }

    /// Combine a non-empty list of readings into a single combined discourse reading.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn combine_readings(&self, readings: &[Reading]) -> Result<Reading>;

    /// Translate a [`Reading`] into a first-order logic [`Expression`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn to_fol(&self, reading: &Reading) -> Result<Expression>;
}

/// Feature-CFG [`ReadingCommand`] backed by [`FeatureEarleyChartParser`] and `SEM` feature extraction.
#[derive(Debug, Clone)]
pub struct CfgReadingCommand {
    parser: FeatureEarleyChartParser,
    semkey: String,
}

impl CfgReadingCommand {
    /// Construct a [`CfgReadingCommand`] from an in-memory [`FeatureGrammar`].
    pub fn from_grammar(grammar: FeatureGrammar) -> Self {
        Self {
            parser: FeatureEarleyChartParser::new(grammar),
            semkey: "SEM".to_string(),
        }
    }

    /// Construct a [`CfgReadingCommand`] from an existing [`FeatureEarleyChartParser`].
    pub fn from_parser(parser: FeatureEarleyChartParser) -> Self {
        Self {
            parser,
            semkey: "SEM".to_string(),
        }
    }

    /// Load a `.fcfg` grammar (e.g. `"grammars/book_grammars/discourse.fcfg"`) via `finder`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn load_with_finder(finder: &DataFinder, grammar_resource: &str) -> Result<Self> {
        let loaded = load_parser_with_finder(finder, grammar_resource)?;
        match loaded {
            LoadedParser::Fcfg(parser) => Ok(Self::from_parser(parser)),
            _ => Err(inf_err(format!(
                "resource '{grammar_resource}' did not load as a feature grammar (.fcfg)"
            ))),
        }
    }

    /// Override the semantic feature key name (default `"SEM"`).
    pub fn with_semkey(mut self, semkey: impl Into<String>) -> Self {
        self.semkey = semkey.into();
        self
    }
}

impl ReadingCommand for CfgReadingCommand {
    fn parse_to_readings(&self, sentence: &str) -> Result<Vec<Reading>> {
        let tokens: Vec<&str> = sentence.split_whitespace().collect();
        let trees = self.parser.parse(&tokens)?;
        let mut readings = Vec::with_capacity(trees.len());
        for tree in trees {
            let expr = root_semrep(&tree, &self.semkey)?;
            readings.push(Reading::Fol(expr));
        }
        Ok(readings)
    }

    fn combine_readings(&self, readings: &[Reading]) -> Result<Reading> {
        let mut iter = readings.iter();
        let Some(first) = iter.next() else {
            return Err(inf_err("cannot combine an empty list of readings"));
        };
        let mut acc = self.to_fol(first)?;
        for r in iter {
            let rhs = self.to_fol(r)?;
            acc = Expression::And {
                first: Box::new(acc),
                second: Box::new(rhs),
            };
        }
        Ok(Reading::Fol(acc))
    }

    fn to_fol(&self, reading: &Reading) -> Result<Expression> {
        match reading {
            Reading::Fol(expr) => Ok(expr.clone()),
            Reading::Drt(drs) => drs.fol(),
        }
    }
}

/// Thread-safe dependency parser callback type for [`DrtGlueReadingCommand`].
pub type DepParseFn = Arc<dyn Fn(&[&str]) -> Result<Vec<DependencyGraph>> + Send + Sync>;

/// DRT Glue Semantics [`ReadingCommand`] combining [`DrtGlue`] with an injected dependency parser.
pub struct DrtGlueReadingCommand {
    glue: DrtGlue,
    dep_parse: DepParseFn,
}

impl fmt::Debug for DrtGlueReadingCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DrtGlueReadingCommand")
            .field("glue", &self.glue)
            .finish()
    }
}

impl DrtGlueReadingCommand {
    /// Construct a [`DrtGlueReadingCommand`] from a [`DrtGlue`] driver and dependency parser closure.
    pub fn new(glue: DrtGlue, dep_parse: DepParseFn) -> Self {
        Self { glue, dep_parse }
    }
}

impl ReadingCommand for DrtGlueReadingCommand {
    fn parse_to_readings(&self, sentence: &str) -> Result<Vec<Reading>> {
        let tokens: Vec<&str> = sentence.split_whitespace().collect();
        let drt_readings = self
            .glue
            .parse_to_meaning_with(&tokens, |t| (self.dep_parse)(t))?;
        Ok(drt_readings.into_iter().map(Reading::Drt).collect())
    }

    fn process_thread(&self, sentence_readings: &[Reading]) -> Result<Vec<Reading>> {
        match self.combine_readings(sentence_readings) {
            Ok(combined) => Ok(vec![combined]),
            Err(_) => Ok(Vec::new()),
        }
    }

    fn combine_readings(&self, readings: &[Reading]) -> Result<Reading> {
        let mut iter = readings.iter();
        let Some(first) = iter.next() else {
            return Err(inf_err("cannot combine an empty list of DRT readings"));
        };
        let Reading::Drt(mut acc) = first.clone() else {
            return Err(inf_err("DrtGlueReadingCommand requires DRT readings"));
        };
        for r in iter {
            let Reading::Drt(next) = r.clone() else {
                return Err(inf_err("DrtGlueReadingCommand requires DRT readings"));
            };
            acc = acc.concat(next);
        }
        let simplified = acc.simplify()?;
        let resolved = resolve_anaphora(&simplified)?;
        Ok(Reading::Drt(resolved))
    }

    fn to_fol(&self, reading: &Reading) -> Result<Expression> {
        match reading {
            Reading::Drt(drs) => drs.fol(),
            Reading::Fol(expr) => Ok(expr.clone()),
        }
    }
}

/// Pure-return, thread-safe discourse analyzer checking ambiguity, consistency, and informativeness.
///
/// When `model_builder` is `Some(mb)`, thread consistency delegates to `mb.build_model(None, &assumptions)`.
/// When `model_builder` is `None`, thread consistency falls back to refutation checking via
/// the injected `prover` (`!prover.prove(None, &assumptions)?`).
pub struct DiscourseTester {
    input: Vec<String>,
    sentences: BTreeMap<String, String>,
    readings: BTreeMap<String, BTreeMap<String, Reading>>,
    threads: BTreeMap<String, Vec<String>>,
    filtered_threads: BTreeMap<String, Vec<String>>,
    reading_command: Arc<dyn ReadingCommand>,
    prover: Arc<dyn Prover>,
    model_builder: Option<Arc<dyn ModelBuilder>>,
    background: Vec<Expression>,
}

impl fmt::Debug for DiscourseTester {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscourseTester")
            .field("sentences", &self.sentences)
            .field("threads", &self.threads)
            .field("filtered_threads", &self.filtered_threads)
            .field("has_model_builder", &self.model_builder.is_some())
            .field("background_len", &self.background.len())
            .finish()
    }
}

impl DiscourseTester {
    /// Create a [`DiscourseTester`] with explicit `reading_command`, `prover`, optional
    /// `model_builder`, and `background` axioms.
    pub fn new(
        input: Vec<String>,
        reading_command: Arc<dyn ReadingCommand>,
        prover: Arc<dyn Prover>,
        model_builder: Option<Arc<dyn ModelBuilder>>,
        background: Vec<Expression>,
    ) -> Self {
        let sentences = build_sentence_map(&input);
        Self {
            input,
            sentences,
            readings: BTreeMap::new(),
            threads: BTreeMap::new(),
            filtered_threads: BTreeMap::new(),
            reading_command,
            prover,
            model_builder,
            background,
        }
    }

    /// Borrow the ordered `s0`, `s1`, ... sentence map.
    pub fn sentences(&self) -> &BTreeMap<String, String> {
        &self.sentences
    }

    /// Borrow the background FOL assumptions.
    pub fn background(&self) -> &[Expression] {
        &self.background
    }

    /// Append background FOL axioms and recompute readings and threads.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn add_background(&mut self, formulas: Vec<Expression>) -> Result<()> {
        self.background.extend(formulas);
        self.recompute()
    }

    /// Parse and return readings for a single ad-hoc `sentence` without mutating discourse state.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn sentence_readings(&self, sentence: &str) -> Result<Vec<Reading>> {
        let mut raw = self.reading_command.parse_to_readings(sentence)?;
        for r in &mut raw {
            *r = r.simplify()?;
        }
        raw.sort_by_key(ToString::to_string);
        Ok(raw)
    }

    /// Append a sentence to the discourse and recompute readings and threads.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn add_sentence(&mut self, sentence: impl Into<String>) -> Result<()> {
        self.input.push(sentence.into());
        self.sentences = build_sentence_map(&self.input);
        self.recompute()
    }

    /// Remove the first matching occurrence of `sentence` from the discourse.
    ///
    /// Returns `Ok(true)` if removed (and recomputed), or `Ok(false)` if not found.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn retract_sentence(&mut self, sentence: &str) -> Result<bool> {
        let Some(pos) = self.input.iter().position(|s| s == sentence) else {
            return Ok(false);
        };
        self.input.remove(pos);
        self.sentences = build_sentence_map(&self.input);
        self.recompute()?;
        Ok(true)
    }

    /// Compute and borrow the per-sentence readings map (`sid -> (rid -> Reading)`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn readings(&mut self) -> Result<&BTreeMap<String, BTreeMap<String, Reading>>> {
        self.recompute()?;
        Ok(&self.readings)
    }

    /// Compute and borrow all discourse threads (`tid -> Vec<rid>`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn threads(&mut self) -> Result<&BTreeMap<String, Vec<String>>> {
        self.recompute()?;
        Ok(&self.threads)
    }

    /// Compute and borrow only consistent discourse threads (`tid -> Vec<rid>`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn filtered_threads(&mut self) -> Result<&BTreeMap<String, Vec<String>>> {
        self.recompute()?;
        Ok(&self.filtered_threads)
    }

    /// Expand a thread ID (`"d0"`, ...) into `(reading_id, Reading)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn expand_threads(&self, thread_id: &str) -> Result<Vec<(String, Reading)>> {
        let Some(rids) = self.threads.get(thread_id) else {
            return Err(inf_err(format!(
                "unknown discourse thread ID '{thread_id}'"
            )));
        };
        let mut out = Vec::with_capacity(rids.len());
        for rid in rids {
            let sid = rid.split('-').next().unwrap_or("");
            let Some(reading) = self.readings.get(sid).and_then(|m| m.get(rid)) else {
                return Err(inf_err(format!(
                    "missing reading '{rid}' while expanding thread '{thread_id}'"
                )));
            };
            out.push((rid.clone(), reading.clone()));
        }
        Ok(out)
    }

    /// Check consistency of every discourse thread, returning `(thread_id, is_consistent)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn check_consistency(&mut self) -> Result<Vec<(String, bool)>> {
        self.construct_readings()?;
        self.construct_threads_and_check()
    }

    /// Check informativeness of adding `sentence` against every current discourse thread.
    ///
    /// Returns `(thread_id, candidate_reading, is_informative)` triples, where
    /// `is_informative == true` means `candidate_reading` is NOT entailed by the thread plus
    /// background assumptions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn check_informativeness(
        &mut self,
        sentence: &str,
    ) -> Result<Vec<(String, Reading, bool)>> {
        self.recompute()?;
        let candidate_readings = self.sentence_readings(sentence)?;
        let mut report = Vec::new();
        for tid in self.threads.keys() {
            let thread_readings: Vec<Reading> = self
                .expand_threads(tid)?
                .into_iter()
                .map(|(_, r)| r)
                .collect();
            let processed = self.reading_command.process_thread(&thread_readings)?;
            let mut assumptions = Vec::with_capacity(processed.len() + self.background.len());
            for r in &processed {
                assumptions.push(self.reading_command.to_fol(r)?);
            }
            assumptions.extend(self.background.iter().cloned());

            for cand in &candidate_readings {
                let goal = self.reading_command.to_fol(cand)?;
                let entailed = self.prover.prove(Some(&goal), &assumptions)?;
                report.push((tid.clone(), cand.clone(), !entailed));
            }
        }
        Ok(report)
    }

    /// Cartesian product helper multiplying existing `discourse` threads by new `readings`.
    pub fn multiply(discourse: &[Vec<String>], readings: &[String]) -> Vec<Vec<String>> {
        let mut out = Vec::with_capacity(discourse.len().saturating_mul(readings.len()));
        for prefix in discourse {
            for r in readings {
                let mut next = prefix.clone();
                next.push(r.clone());
                out.push(next);
            }
        }
        out
    }

    fn recompute(&mut self) -> Result<()> {
        self.construct_readings()?;
        let _ = self.construct_threads_and_check()?;
        Ok(())
    }

    fn construct_readings(&mut self) -> Result<()> {
        self.readings.clear();
        for (sid, sentence) in &self.sentences {
            let mut parsed = self.reading_command.parse_to_readings(sentence)?;
            for r in &mut parsed {
                *r = r.simplify()?;
            }
            parsed.sort_by_key(ToString::to_string);
            let mut per_sent = BTreeMap::new();
            for (rid_idx, reading) in parsed.into_iter().enumerate() {
                per_sent.insert(format!("{sid}-r{rid_idx}"), reading);
            }
            self.readings.insert(sid.clone(), per_sent);
        }
        Ok(())
    }

    fn construct_threads_and_check(&mut self) -> Result<Vec<(String, bool)>> {
        let mut thread_list: Vec<Vec<String>> = vec![Vec::new()];
        for per_sent in self.readings.values() {
            let rids: Vec<String> = per_sent.keys().cloned().collect();
            thread_list = Self::multiply(&thread_list, &rids);
        }
        self.threads.clear();
        for (idx, thread) in thread_list.into_iter().enumerate() {
            self.threads.insert(format!("d{idx}"), thread);
        }

        let mut results = Vec::with_capacity(self.threads.len());
        self.filtered_threads.clear();
        let tids: Vec<String> = self.threads.keys().cloned().collect();
        for tid in tids {
            let thread_readings: Vec<Reading> = self
                .expand_threads(&tid)?
                .into_iter()
                .map(|(_, r)| r)
                .collect();
            let processed = self.reading_command.process_thread(&thread_readings)?;
            let consistent = if processed.is_empty() {
                false
            } else {
                let mut assumptions = Vec::with_capacity(processed.len() + self.background.len());
                for r in &processed {
                    assumptions.push(self.reading_command.to_fol(r)?);
                }
                assumptions.extend(self.background.iter().cloned());
                if let Some(ref mb) = self.model_builder {
                    mb.build_model(None, &assumptions)?.is_some()
                } else {
                    match self.prover.prove(None, &assumptions) {
                        Ok(proved_contradiction) => !proved_contradiction,
                        // Bounded refutation search exhausted without closing: treat as consistent.
                        Err(NltkError::Domain {
                            module: "inference",
                            ..
                        }) => true,
                        Err(err) => return Err(err),
                    }
                }
            };
            results.push((tid.clone(), consistent));
            if consistent && let Some(t) = self.threads.get(&tid).cloned() {
                self.filtered_threads.insert(tid, t);
            }
        }
        Ok(results)
    }
}

fn build_sentence_map(input: &[String]) -> BTreeMap<String, String> {
    input
        .iter()
        .enumerate()
        .map(|(i, s)| (format!("s{i}"), s.clone()))
        .collect()
}

/// Parse a `.fol` text buffer of line-separated first-order formulas, skipping comments (`#`)
/// and blank lines.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn load_fol(content: &str) -> Result<Vec<Expression>> {
    let mut statements = Vec::new();
    for (linenum, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let expr = Expression::from_string(line).map_err(|err| {
            inf_err(format!(
                "unable to parse FOL line {}: {line} ({err})",
                linenum + 1
            ))
        })?;
        statements.push(expr);
    }
    Ok(statements)
}
