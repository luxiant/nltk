//! Transformation-Based Learning ([`Feature`], [`FeatureKind`], [`Template`], [`TagRule`],
//! [`error_list`]).
//!
//! Mirrors Python `nltk.tbl` without global mutable template registries (`ALLTEMPLATES`),
//! using immutable templates and non-interacting two-pass rule application.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::tbl::{Feature, FeatureKind, TagRule, Template};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let feat = Feature::new(FeatureKind::Word, vec![0])?;
//! let template = Template::new(vec![feat.clone()])?;
//! let rule = TagRule::new(
//!     template.id(),
//!     Some("NN".to_owned()),
//!     Some("VB".to_owned()),
//!     vec![(feat, Some("run".to_owned()))],
//! );
//! assert_eq!(rule.original_tag.as_deref(), Some("NN"));
//! assert_eq!(rule.replacement_tag.as_deref(), Some("VB"));
//! # Ok(())
//! # }
//! ```

pub mod erroranalysis;
pub mod feature;
pub mod rule;
pub mod template;

pub use erroranalysis::error_list;
pub use feature::{Feature, FeatureKind};
pub use rule::{RuleFormat, TagRule};
pub use template::Template;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::NlpLimits;
    use nltk_resf_infra::NltkError;

    fn tagged(pairs: &[(&str, &str)]) -> Vec<(String, Option<String>)> {
        pairs
            .iter()
            .map(|(w, t)| ((*w).to_owned(), Some((*t).to_owned())))
            .collect()
    }

    #[test]
    fn feature_range_expand_and_set_relations_match_nltk_doctests() {
        let f_range = Feature::pos_range(-3, -1).unwrap();
        assert_eq!(f_range.positions(), &[-3, -2, -1]);
        assert_eq!(f_range.end, Some(-1));
        assert_eq!(f_range.to_string(), "Pos([-3, -2, -1])");
        assert!(Feature::pos_range(2, 1).is_err());

        let expanded = Feature::expand(FeatureKind::Word, &[-3, -2, -1], &[1, 2], false).unwrap();
        let rendered: Vec<String> = expanded.iter().map(ToString::to_string).collect();
        assert_eq!(
            rendered,
            vec![
                "Word([-3])",
                "Word([-2])",
                "Word([-1])",
                "Word([-3, -2])",
                "Word([-2, -1])",
            ]
        );

        let excl = Feature::expand(FeatureKind::Word, &[-2, -1, 0], &[1, 2], true).unwrap();
        assert_eq!(excl.len(), 3);
        assert!(Feature::expand(FeatureKind::Word, &[-2, -1], &[0], false).is_err());

        let w3 = Feature::word(vec![-3, -2, -1]).unwrap();
        let w2 = Feature::word(vec![-3, -2]).unwrap();
        let w0 = Feature::word(vec![0]).unwrap();
        let p2 = Feature::pos(vec![-3, -2]).unwrap();
        assert!(w3.is_superset(&w2));
        assert!(!w3.is_superset(&p2));
        assert!(w3.intersects(&w2));
        assert!(!w3.intersects(&w0));
        assert!(!w3.intersects(&p2));
    }

    #[test]
    fn template_expand_matches_nltk_713_count_and_enforces_limit() {
        let wordtpls = Feature::expand(FeatureKind::Word, &[-2, -1, 0, 1], &[1, 2], false).unwrap();
        let postpls =
            Feature::expand(FeatureKind::Pos, &[-3, -2, -1, 0, 1, 2], &[1, 2, 3], true).unwrap();
        assert_eq!(wordtpls.len(), 7);
        assert_eq!(postpls.len(), 9);

        let expanded = Template::expand(
            &[wordtpls.clone(), wordtpls.clone(), postpls.clone(), postpls],
            None,
            true,
            &NlpLimits::default(),
        )
        .unwrap();
        assert_eq!(expanded.len(), 713);
        assert_eq!(expanded[0].id(), "000");

        let tiny = NlpLimits::default().with_max_templates(5);
        let err = Template::expand(&[wordtpls], None, true, &tiny).unwrap_err();
        assert!(matches!(err, NltkError::InvalidArgument { .. }));
    }

    #[test]
    fn rule_formats_and_non_self_interacting_apply() {
        let r = TagRule::from_tags(
            "23",
            "VB",
            "NN",
            vec![(Feature::pos(vec![-2, -1]).unwrap(), "DT".to_owned())],
        );
        assert_eq!(r.format(RuleFormat::Str), "VB->NN if Pos:DT@[-2,-1]");
        assert_eq!(
            r.format(RuleFormat::Repr),
            "Rule('23', 'VB', 'NN', [(Pos([-2, -1]),'DT')])"
        );
        assert_eq!(
            r.format(RuleFormat::Verbose),
            "VB -> NN if the Pos of words i-2...i-1 is \"DT\""
        );
        assert_eq!(r.format_str("str").unwrap(), r.format(RuleFormat::Str));
        assert!(r.format_str("not_found").is_err());

        // Rule: NN -> VB if Pos:NN@[-1]. Applying on [NN, NN, NN] must change indices 1 and 2
        // simultaneously without index 1's mutation preventing index 2 from matching.
        let chain_rule = TagRule::from_tags(
            "000",
            "NN",
            "VB",
            vec![(Feature::pos(vec![-1]).unwrap(), "NN".to_owned())],
        );
        let mut sent = tagged(&[("a", "NN"), ("b", "NN"), ("c", "NN")]);
        let changed = chain_rule.apply(&mut sent, None);
        assert_eq!(changed, vec![1, 2]);
        assert_eq!(sent[0].1.as_deref(), Some("NN"));
        assert_eq!(sent[1].1.as_deref(), Some("VB"));
        assert_eq!(sent[2].1.as_deref(), Some("VB"));

        // Out-of-bounds checks must never panic.
        assert!(!chain_rule.applies(&sent, 0));
        assert!(!chain_rule.applies(&sent, 99));
    }

    #[test]
    fn error_list_formats_mismatches_and_handles_unicode() {
        let gold = vec![tagged(&[("The", "DT"), ("고양이", "NN"), ("runs", "VBZ")])];
        let pred = vec![tagged(&[("The", "DT"), ("고양이", "VB"), ("runs", "VBZ")])];
        let lines = error_list(&gold, &pred).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("left context"));
        assert!(lines[1].contains("고양이/VB->NN"));
        assert!(lines[1].contains("The/DT"));
        assert!(lines[1].contains("runs/VBZ"));
    }
}
