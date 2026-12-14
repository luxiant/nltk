//! Transformation-based learning rules (`TagRule`, `RuleFormat`).

use std::fmt;

use nltk_resf_infra::{NltkError, Result};

use crate::tbl::feature::Feature;

// DD:DQ-16 — Mark extensible domain enums as #[non_exhaustive].
// DD:DQ-103 — Provide typed formatting modes matching NLTK Rule.format("str"|"repr"|"verbose").
/// Formatting style for rendering a [`TagRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RuleFormat {
    /// Compact predicate-logic style (`VB->NN if Pos:DT@[-2,-1]`).
    Str,
    /// Constructor representation (`Rule('23', 'VB', 'NN', [(Pos([-2, -1]),'DT')])`).
    Repr,
    /// Human-readable sentence form (`VB -> NN if the Pos of words i-2...i-1 is "DT"`).
    Verbose,
}

// DD:F-3 — Deterministic Ord/Eq/Hash value type for TBL rule indexing and tie-breaking.
// DD:DQ-103 — Implement bounds-safe TagRule with non-self-interacting batch apply and 3 formats.
/// Transformation rule that replaces `original_tag` with `replacement_tag` when all
/// `(feature, value)` conditions hold at a token index.
///
/// Within each condition, offsets in `feature.positions` are combined with logical OR; across
/// conditions in `conditions`, requirements are combined with logical AND. Out-of-bounds offsets
/// never panic and simply fail to match.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TagRule {
    /// Identifier of the generating template (for example, `"000"`).
    pub template_id: String,
    /// Current tag required at the target token position.
    pub original_tag: Option<String>,
    /// Replacement tag assigned when the rule triggers.
    pub replacement_tag: Option<String>,
    /// Conjunction of `(Feature, expected_value)` conditions.
    pub conditions: Vec<(Feature, Option<String>)>,
}

impl TagRule {
    /// Construct a new [`TagRule`] with full `Option<String>` tag support (including `None` tags).
    pub fn new(
        template_id: impl Into<String>,
        original_tag: Option<String>,
        replacement_tag: Option<String>,
        conditions: Vec<(Feature, Option<String>)>,
    ) -> Self {
        Self {
            template_id: template_id.into(),
            original_tag,
            replacement_tag,
            conditions,
        }
    }

    /// Convenience constructor when both tags and all condition values are concrete strings.
    pub fn from_tags(
        template_id: impl Into<String>,
        original_tag: impl Into<String>,
        replacement_tag: impl Into<String>,
        conditions: Vec<(Feature, String)>,
    ) -> Self {
        Self {
            template_id: template_id.into(),
            original_tag: Some(original_tag.into()),
            replacement_tag: Some(replacement_tag.into()),
            conditions: conditions
                .into_iter()
                .map(|(feat, val)| (feat, Some(val)))
                .collect(),
        }
    }

    /// Return the generating template identifier.
    pub fn template_id(&self) -> &str {
        &self.template_id
    }

    /// Return `true` if this rule triggers at `index` in `tokens`.
    ///
    /// Out-of-bounds indices and relative offsets safely evaluate to `false` without panicking.
    pub fn applies(&self, tokens: &[(String, Option<String>)], index: usize) -> bool {
        let Some((_, current_tag)) = tokens.get(index) else {
            return false;
        };
        if current_tag != &self.original_tag {
            return false;
        }
        for (feature, expected) in &self.conditions {
            let mut matched = false;
            for &offset in feature.positions() {
                if let Some(actual) = feature.extract_at_offset(tokens, index, offset)
                    && &actual == expected
                {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return false;
            }
        }
        true
    }

    /// Apply this rule at `positions` (or at every token index if `positions` is `None`).
    ///
    /// Matching positions are collected first and mutated in a second pass so that a rule
    /// cannot interact with its own changes within the same sentence. Returns the modified
    /// token indices in order.
    pub fn apply(
        &self,
        tokens: &mut [(String, Option<String>)],
        positions: Option<&[usize]>,
    ) -> Vec<usize> {
        let changed: Vec<usize> = match positions {
            Some(pos_list) => pos_list
                .iter()
                .copied()
                .filter(|&i| self.applies(tokens, i))
                .collect(),
            None => (0..tokens.len())
                .filter(|&i| self.applies(tokens, i))
                .collect(),
        };
        for &idx in &changed {
            if let Some(slot) = tokens.get_mut(idx) {
                slot.1 = self.replacement_tag.clone();
            }
        }
        changed
    }

    /// Render this rule according to `fmt`.
    pub fn format(&self, fmt: RuleFormat) -> String {
        match fmt {
            RuleFormat::Str => self.format_compact(),
            RuleFormat::Repr => self.format_repr(),
            RuleFormat::Verbose => self.format_verbose(),
        }
    }

    /// Render this rule from an NLTK format spec string (`"str"`, `"repr"`, or `"verbose"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn format_str(&self, spec: &str) -> Result<String> {
        match spec {
            "str" => Ok(self.format(RuleFormat::Str)),
            "repr" => Ok(self.format(RuleFormat::Repr)),
            "verbose" => Ok(self.format(RuleFormat::Verbose)),
            _ => Err(NltkError::invalid_argument(
                "fmt",
                format!("unknown rule format spec: {spec}"),
            )),
        }
    }

    fn format_compact(&self) -> String {
        let orig = display_opt_tag(self.original_tag.as_deref());
        let repl = display_opt_tag(self.replacement_tag.as_deref());
        let conds: Vec<String> = self
            .conditions
            .iter()
            .map(|(feat, val)| {
                let positions: Vec<String> =
                    feat.positions().iter().map(ToString::to_string).collect();
                format!(
                    "{}:{}@[{}]",
                    feat.property_name(),
                    display_opt_tag(val.as_deref()),
                    positions.join(",")
                )
            })
            .collect();
        format!("{orig}->{repl} if {}", conds.join(" & "))
    }

    fn format_repr(&self) -> String {
        let orig = py_repr_opt(self.original_tag.as_deref());
        let repl = py_repr_opt(self.replacement_tag.as_deref());
        let conds: Vec<String> = self
            .conditions
            .iter()
            .map(|(feat, val)| format!("({feat},{})", py_repr_opt(val.as_deref())))
            .collect();
        format!(
            "Rule('{}', {orig}, {repl}, [{}])",
            self.template_id,
            conds.join(", ")
        )
    }

    fn format_verbose(&self) -> String {
        let orig = display_opt_tag(self.original_tag.as_deref());
        let repl = display_opt_tag(self.replacement_tag.as_deref());
        let replacement = format!("{orig} -> {repl}");
        if self.conditions.is_empty() {
            return replacement;
        }
        let conds: Vec<String> = self
            .conditions
            .iter()
            .map(|(feat, val)| {
                format!(
                    "the {} of {} is \"{}\"",
                    feat.property_name(),
                    range_to_verbose(feat.positions()),
                    display_opt_tag(val.as_deref())
                )
            })
            .collect();
        format!("{replacement} if {}", conds.join(", and "))
    }
}

impl fmt::Display for TagRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_compact())
    }
}

fn display_opt_tag(tag: Option<&str>) -> &str {
    match tag {
        Some(t) => t,
        None => "None",
    }
}

fn py_repr_opt(tag: Option<&str>) -> String {
    match tag {
        Some(s) => {
            if s.contains('\'') && !s.contains('"') {
                format!("\"{s}\"")
            } else {
                let escaped = s.replace('\\', "\\\\").replace('\'', "\\'");
                format!("'{escaped}'")
            }
        }
        None => "None".to_owned(),
    }
}

fn range_to_verbose(positions: &[isize]) -> String {
    if positions.len() == 1 {
        let p = positions[0];
        return match p {
            0 => "this word".to_owned(),
            -1 => "the preceding word".to_owned(),
            1 => "the following word".to_owned(),
            n if n < 0 => format!("word i-{}", n.unsigned_abs()),
            n => format!("word i+{n}"),
        };
    }
    let Some(&mn) = positions.iter().min() else {
        return "words {}".to_owned();
    };
    let Some(&mx) = positions.iter().max() else {
        return "words {}".to_owned();
    };
    if mx.checked_sub(mn).and_then(|d| usize::try_from(d).ok()) == Some(positions.len() - 1) {
        format!("words i{mn:+}...i{mx:+}")
    } else {
        let parts: Vec<String> = positions.iter().map(|d| format!("i{d:+}")).collect();
        format!("words {{{}}}", parts.join(","))
    }
}
