//! Combinatory Categorial Grammar (CCG) categories, combinators, deterministic lexicon parser,
//! CYK chart parser with lambda-calculus semantic composition, and pure derivation formatting.
//!
//! Mirrors Python `nltk.ccg` ([`CCGLexicon`], [`CCGChartParser`], [`DefaultRuleSet`],
//! [`format_ccg_derivation`]) with explicit category-depth and parse-tree-node bounds.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_parse::ccg::{CCGChartParser, CCGLexicon, DefaultRuleSet};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let lex = CCGLexicon::from_string(":- S, NP\ndogs => NP\nbark => S\\NP\n", false)?;
//! let parser = CCGChartParser::new(lex, DefaultRuleSet);
//! let parses = parser.parse(&["dogs", "bark"])?;
//! assert_eq!(parses.len(), 1);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod chart;
pub mod combinator;
pub mod lexicon;
pub(crate) mod logic;

pub use api::{CcgCategory, CcgSubst, Direction};
pub use chart::{
    CCGChart, CCGChartParser, CCGEdge, CCGLeafEdge, CcgChartEdge, CcgTree, CcgTreeLabel,
    ccg_tree_to_string_tree, format_ccg_derivation,
};
pub use combinator::{
    ApplicationRuleSet, CcgRuleKind, CompositionRuleSet, DefaultRuleSet, SubstitutionRuleSet,
    TypeRaiseRuleSet,
};
pub use lexicon::{CCGLexicon, DEFAULT_MAX_CCG_CAT_LEN, Token, parse_category};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::ParseLimits;
    use nltk_resf_core::logic::Expression;

    #[test]
    fn ccg_relative_clauses_substitution_and_conjunction_match_doctest() {
        let lex = CCGLexicon::from_string(
            r#"
            :- S, NP, N, VP
            Det :: NP/N
            Pro :: NP
            Modal :: S\NP/VP
            TV :: VP/NP
            DTV :: TV/NP
            the => Det
            that => Det
            that => NP
            I => Pro
            you => Pro
            we => Pro
            chef => N
            cake => N
            children => N
            dough => N
            will => Modal
            and => var\.,var/.,var
            to => VP[to]/VP
            without => (VP\VP)/VP[ing]
            cook => TV
            eat => TV
            cooking => VP[ing]/NP
            is => (S\NP)/NP
            prefer => (S\NP)/NP
            which => (N\N)/(S/NP)
            "#,
            false,
        )
        .unwrap();

        let parser = CCGChartParser::new(lex.clone(), DefaultRuleSet);
        let p1 = parser.parse(&["you", "prefer", "that", "cake"]).unwrap();
        assert!(!p1.is_empty());
        let deriv = format_ccg_derivation(&p1[0]);
        assert!(deriv.contains("you"));
        assert!(deriv.contains("S"));

        let p2 = parser
            .parse(&["that", "is", "the", "cake", "which", "you", "prefer"])
            .unwrap();
        assert!(!p2.is_empty());

        let sent = [
            "that", "is", "the", "dough", "which", "you", "will", "eat", "without", "cooking",
        ];
        let mut nosub_rules = Vec::new();
        nosub_rules.extend_from_slice(ApplicationRuleSet);
        nosub_rules.extend_from_slice(CompositionRuleSet);
        nosub_rules.extend_from_slice(TypeRaiseRuleSet);
        let nosub = CCGChartParser::new(lex, &nosub_rules);
        assert!(nosub.parse(&sent).unwrap().is_empty());
        assert!(!parser.parse(&sent).unwrap().is_empty());
    }

    #[test]
    fn ccg_semantics_matches_doctest_seven_parses() {
        let lex = CCGLexicon::from_string(
            r#"
            :- S, NP, N
            She => NP {she}
            has => (S\NP)/NP {\x y.have(y, x)}
            a => NP/N {\P.exists z.P(z)}
            book => N {book}
            "#,
            true,
        )
        .unwrap();
        let parser = CCGChartParser::new(lex, DefaultRuleSet);
        let parses = parser.parse(&["She", "has", "a", "book"]).unwrap();
        assert_eq!(parses.len(), 7);
        let expected = Expression::from_string("have(she,exists x.book(x))").unwrap();
        for tree in &parses {
            assert_eq!(tree.label().token.semantics(), Some(&expected));
        }
    }

    #[test]
    fn ccg_security_redos_depth_and_recognition_dos_guards() {
        // CWE-1333: long `=` run terminates linearly and fails cleanly.
        let crafted = format!("a{}", "=".repeat(200_000));
        assert!(CCGLexicon::from_string(&crafted, false).is_err());

        // Variable direction and double-underscore rejection from test_ccg_dir.py.
        let var_lex = CCGLexicon::from_string(
            r#"
            :- S, NP
            quickly => (S\_NP)/(S\_NP)
            "#,
            false,
        )
        .unwrap();
        assert!(var_lex.categories("quickly").is_some());
        let bad_lex = ":- S, NP\nbad => (S\\__NP)/(S\\_NP)\n";
        assert!(CCGLexicon::from_string(bad_lex, false).is_err());

        // CWE-674: depth cap enforced.
        let deep = format!(":- S\na => {}S{}\n", "(".repeat(20), ")".repeat(20));
        let tight_depth = ParseLimits::default().with_max_ccg_cat_depth(10);
        assert!(CCGLexicon::from_string_with_limits(&deep, false, &tight_depth).is_err());

        // Composable lexicon recognition DoS bounded by max_edges/max_steps.
        let dos_lex =
            CCGLexicon::from_string(":- S\na => S\na => S/S\na => S\\S\n", false).unwrap();
        let bounded = CCGChartParser::with_limits(
            dos_lex,
            DefaultRuleSet,
            ParseLimits::default().with_max_edges(200),
        )
        .unwrap();
        let long_sent: Vec<&str> = vec!["a"; 40];
        assert!(bounded.parse(&long_sent).is_err());
    }
}
