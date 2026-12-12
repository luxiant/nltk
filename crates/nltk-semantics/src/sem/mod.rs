//! Formal semantic interpretation modules: model evaluation, Cooper storage, batch utilities,
//! DRT, linear logic, Glue Semantics, relation extraction, Skolemization, Hole Semantics, and LFG.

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
