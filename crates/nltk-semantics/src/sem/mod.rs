//! Formal semantic interpretation modules: model evaluation ([`evaluate`]), Cooper storage
//! ([`cooper_storage`]), batch utilities ([`util`]), DRT ([`drt`]), linear logic
//! ([`linearlogic`]), Glue Semantics ([`glue`]), relation extraction ([`relextract`]),
//! Skolemization ([`mod@skolemize`]), Hole Semantics ([`hole`]), and LFG ([`lfg`]).
//!
//! Mirrors Python `nltk.sem` with three-valued [`EvalValue`] short-circuiting, bounded DRT
//! parsing and anaphora resolution, and stateless three-tier file readers.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_semantics::sem::{Assignment, DrtParser, EvalValue, Model, read_valuation};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let val = read_valuation("mary => m\nsing => {m}")?;
//! let dom = val.domain();
//! let model = Model::new(dom.clone(), val)?;
//! assert_eq!(model.evaluate("sing(mary)", &Assignment::empty(dom))?, EvalValue::Bool(true));
//!
//! let drs = DrtParser::default().parse("([x], [man(x), walk(x)])")?;
//! assert_eq!(drs.fol()?.to_string(), "exists x.(man(x) & walk(x))");
//! # Ok(())
//! # }
//! ```

pub mod cooper_storage;
pub mod drt;
pub mod evaluate;
pub mod glue;
pub mod hole;
pub mod lfg;
pub mod linearlogic;
pub mod relextract;
pub mod skolemize;
pub mod util;

pub use cooper_storage::{
    CooperStore, parse_with_bindops, parse_with_bindops_with_finder, parse_with_bindops_with_parser,
};
pub use drt::{DRS, DrtExpression, DrtParser, resolve_anaphora, resolve_anaphora_with_limits};
pub use evaluate::{
    Assignment, EvalValue, Model, Valuation, ValuationDecoder, ValuationValue, arity, is_rel,
    max_binder_depth, read_valuation, read_valuation_with_limits, set2rel,
};
pub use glue::{DrtGlue, DrtGlueFormula, Glue, GlueDict, GlueFormula};
pub use hole::{
    Constraint, HoleSemantics, hole_readings, hole_readings_with_finder, hole_readings_with_parser,
    hole_readings_with_parser_and_limits,
};
pub use lfg::{FStructValue, FStructure};
pub use linearlogic::{
    BindingDict, DEFAULT_MAX_LINEAR_LOGIC_DEPTH, LinearLogicExpression, LinearLogicParser,
};
pub use relextract::{
    RelCorpus, RelDict, RelDoc, RelToken, SemiRel, class_abbrev, clause, expand_ne_class,
    extract_rels, list2sym, rtuple, semi_rel2reldict, tree2semi_rel, tree2semi_rel_untagged,
};
pub use skolemize::{skolem_function, skolemize, skolemize_with_max_nodes, to_cnf};
pub use util::{
    evaluate_sents, evaluate_sents_with, evaluate_sents_with_finder, evaluate_sents_with_grammar,
    interpret_sents, interpret_sents_with, interpret_sents_with_finder,
    interpret_sents_with_grammar, parse_sents, parse_sents_with, parse_sents_with_finder,
    parse_sents_with_grammar, read_sents_from_root, read_sents_str, read_sents_with_finder,
    root_semrep,
};
