//! First-order automated theorem proving, discourse reasoning, and nonmonotonic inference.

pub mod api;
pub mod discourse;
pub mod nonmonotonic;
pub mod resolution;
pub mod tableau;

pub use api::{ModelBuilder, ProofResult, Prover};
pub use discourse::{
    CfgReadingCommand, DepParseFn, DiscourseTester, DrtGlueReadingCommand, Reading, ReadingCommand,
    load_fol,
};
pub use nonmonotonic::{ClosedDomainProver, ClosedWorldProver, UniqueNamesProver, get_domain};
pub use resolution::{
    ANSWER_KEY, Clause, ResolutionBindings, ResolutionProver, clausify, decorate_clauses,
    most_general_unification,
};
pub use tableau::{Agenda, Categories, Context, TableauProver};
