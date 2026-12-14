//! Cooper storage for deterministic quantifier scope ambiguity resolution.

use nltk_resf_core::featstruct::{FeatKey, FeatNode, FeatStruct, FeatValue};
use nltk_resf_core::logic::Expression;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_parse::parse::featurechart::{FeatureChartParser, FeatureParserI, FeatureTree};
use nltk_resf_parse::parse::util::{LoadedParser, load_parser_with_finder};

use crate::limits::SemanticsLimits;

// DD:DQ-139 — Bound Cooper storage scope permutations via SemanticsLimits::max_cooper_readings.
// DD:DQ-141 — Implement CooperStore and stateless 3-tier parse_with_bindops over parse-2 FeatureParserI.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Container for Cooper storage quantifier scope ambiguity resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CooperStore {
    core: Expression,
    store: Vec<Expression>,
    readings: Vec<Expression>,
}

impl CooperStore {
    /// Construct a [`CooperStore`] directly from a core expression and binding operators.
    pub fn new(core: Expression, store: Vec<Expression>) -> Self {
        Self {
            core,
            store,
            readings: Vec::new(),
        }
    }

    /// Extract `CORE` and `STORE` features from a [`FeatStruct`].
    ///
    /// Expects `CORE` to be a [`FeatValue::Expression`] and `STORE` to be either a
    /// [`FeatNode::List`] of [`FeatValue::Expression`] binding operators (`bo(quant, var)`)
    /// or a single [`FeatValue::Expression`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_featstruct(fs: &FeatStruct) -> Result<Self> {
        let Some(FeatValue::Expression(core)) = fs.get(&FeatKey::name("CORE")) else {
            return Err(sem_err(
                "feature structure is not a Cooper storage structure: missing Expression feature 'CORE'",
            ));
        };
        let Some(store_val) = fs.get(&FeatKey::name("STORE")) else {
            return Err(sem_err(
                "feature structure is not a Cooper storage structure: missing feature 'STORE'",
            ));
        };
        let store = match store_val {
            FeatValue::Ref(node_id) => match fs.node(*node_id) {
                Some(FeatNode::List(items)) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        match item {
                            FeatValue::Expression(expr) => out.push(expr.clone()),
                            other => {
                                return Err(sem_err(format!(
                                    "Cooper storage 'STORE' list element must be an Expression, found {other:?}"
                                )));
                            }
                        }
                    }
                    out
                }
                _ => {
                    return Err(sem_err(
                        "Cooper storage 'STORE' reference must point to a FeatNode::List",
                    ));
                }
            },
            FeatValue::Expression(expr) => vec![expr.clone()],
            FeatValue::None => Vec::new(),
            other => {
                return Err(sem_err(format!(
                    "Cooper storage 'STORE' feature has unsupported value {other:?}"
                )));
            }
        };
        Ok(Self::new(core.clone(), store))
    }

    /// Borrow the core semantic representation.
    pub fn core(&self) -> &Expression {
        &self.core
    }

    /// Borrow the stored binding operators (`bo(quant, var)`).
    pub fn store(&self) -> &[Expression] {
        &self.store
    }

    /// Borrow the retrieved scope readings produced by [`Self::s_retrieve`].
    pub fn readings(&self) -> &[Expression] {
        &self.readings
    }

    /// Run S-Retrieval with default [`SemanticsLimits`], populating and returning all readings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn s_retrieve(&mut self) -> Result<&[Expression]> {
        self.s_retrieve_with_limits(&SemanticsLimits::default())
    }

    /// Run S-Retrieval enforcing `limits.max_cooper_readings()`.
    ///
    /// Permutations are generated in deterministic lexicographic index order matching
    /// upstream `CooperStore._permute`, applying each `bo(quant, var)` from inside out.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn s_retrieve_with_limits(&mut self, limits: &SemanticsLimits) -> Result<&[Expression]> {
        limits.validate()?;
        let max_readings = limits.max_cooper_readings();
        let n = self.store.len();

        // Check n! <= max_readings up front so large stores fail fast without exponential work.
        let mut factorial: usize = 1;
        for k in 2..=n {
            match factorial.checked_mul(k) {
                Some(next) if next <= max_readings => factorial = next,
                _ => {
                    return Err(sem_err(format!(
                        "Cooper storage with {n} binding operators exceeds max_cooper_readings ({max_readings})"
                    )));
                }
            }
        }

        let mut perms: Vec<Vec<usize>> = Vec::with_capacity(factorial);
        let indices: Vec<usize> = (0..n).collect();
        generate_permutations(
            &indices,
            &mut Vec::with_capacity(n),
            &mut perms,
            max_readings,
        )?;

        let mut readings = Vec::with_capacity(perms.len());
        for perm in perms {
            let mut term = self.core.clone();
            for idx in perm {
                let bindop = &self.store[idx];
                let (_head, args) = bindop.uncurry();
                if args.len() != 2 {
                    return Err(sem_err(format!(
                        "Cooper storage binding operator '{bindop}' must have exactly 2 arguments (quant, var)"
                    )));
                }
                let quant = args[0].clone();
                let Some(var) = args[1].as_variable() else {
                    return Err(sem_err(format!(
                        "Cooper storage binding operator '{bindop}' second argument must be a variable"
                    )));
                };
                let abstracted = Expression::Lambda {
                    variable: var.clone(),
                    term: Box::new(term),
                };
                term = Expression::apply(quant, abstracted).simplify()?;
            }
            readings.push(term);
        }

        self.readings = readings;
        Ok(&self.readings)
    }
}

fn generate_permutations(
    remaining: &[usize],
    prefix: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
    max_readings: usize,
) -> Result<()> {
    if remaining.is_empty() {
        if out.len() >= max_readings {
            return Err(sem_err(format!(
                "Cooper storage exceeded max_cooper_readings ({max_readings})"
            )));
        }
        out.push(prefix.clone());
        return Ok(());
    }
    for (pos, &item) in remaining.iter().enumerate() {
        let mut next_remaining = Vec::with_capacity(remaining.len() - 1);
        next_remaining.extend_from_slice(&remaining[..pos]);
        next_remaining.extend_from_slice(&remaining[pos + 1..]);
        prefix.push(item);
        generate_permutations(&next_remaining, prefix, out, max_readings)?;
        prefix.pop();
    }
    Ok(())
}

/// Parse `sentence` using a pre-loaded [`FeatureParserI`] with `@`-variable instantiation.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn parse_with_bindops_with_parser<P: FeatureParserI + ?Sized>(
    sentence: &str,
    parser: &P,
) -> Result<Vec<FeatureTree>> {
    let tokens: Vec<&str> = sentence.split_whitespace().collect();
    let chart_parser = FeatureChartParser::new(parser.grammar().clone());
    chart_parser.parse_with_instantiate_vars(&tokens)
}

/// Parse `sentence` by loading a `.fcfg` grammar through an explicit [`DataFinder`] and
/// running [`nltk_resf_parse::parse::featurechart::InstantiateVarsChart`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn parse_with_bindops_with_finder(
    sentence: &str,
    grammar_resource: &str,
    finder: &DataFinder,
) -> Result<Vec<FeatureTree>> {
    let loaded = load_parser_with_finder(finder, grammar_resource)?;
    match loaded {
        LoadedParser::Fcfg(parser) => {
            let tokens: Vec<&str> = sentence.split_whitespace().collect();
            parser.parse_with_instantiate_vars(&tokens)
        }
        _ => Err(sem_err(format!(
            "resource '{grammar_resource}' did not load as a feature grammar (.fcfg)"
        ))),
    }
}

/// Convenience entry point that parses `sentence` using [`DataFinder::from_env`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn parse_with_bindops(sentence: &str, grammar_resource: &str) -> Result<Vec<FeatureTree>> {
    let finder = DataFinder::from_env();
    parse_with_bindops_with_finder(sentence, grammar_resource, &finder)
}
