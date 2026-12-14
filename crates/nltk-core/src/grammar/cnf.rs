//! Chomsky Normal Form (CNF) conversion for [`CFG`] with cycle-safe unitary rule elimination.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nltk_resf_infra::{NltkError, Result};

use super::{CFG, Nonterminal, Production, Symbol};

fn grammar_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("grammar", msg)
}

// DD:DQ-46 — Implement CNF conversion with cycle-safe unitary rule removal (CWE-835 guard).
pub(super) fn to_chomsky_normal_form(
    grammar: &CFG,
    new_token_padding: &str,
    flexible: bool,
) -> Result<CFG> {
    if grammar.is_chomsky_normal_form() {
        return Ok(grammar.clone());
    }
    if !grammar.is_nonempty() {
        return Err(grammar_err(
            "cannot convert CFG with empty productions to Chomsky Normal Form",
        ));
    }

    let step1 = eliminate_start(grammar)?;
    let step2 = binarize(&step1, new_token_padding)?;
    let step3 = remove_mixed_rules(&step2, new_token_padding)?;
    if flexible {
        return Ok(step3);
    }
    let step4 = remove_unitary_rules(&step3);
    let mut seen = BTreeSet::new();
    let mut deduped = Vec::new();
    for prod in step4.productions() {
        if seen.insert(prod.clone()) {
            deduped.push(prod.clone());
        }
    }
    Ok(CFG::new(step4.start().clone(), deduped))
}

fn eliminate_start(grammar: &CFG) -> Result<CFG> {
    let start_sym = Symbol::Nonterminal(grammar.start().clone());
    let appears_on_rhs = grammar
        .productions()
        .iter()
        .any(|p| p.rhs().contains(&start_sym));
    if !appears_on_rhs {
        return Ok(grammar.clone());
    }
    let new_start = Nonterminal::new("S0_SIGMA")?;
    let mut prods = grammar.productions().to_vec();
    prods.push(Production::new(new_start.clone(), vec![start_sym]));
    Ok(CFG::new(new_start, prods))
}

fn binarize(grammar: &CFG, padding: &str) -> Result<CFG> {
    let mut result = Vec::new();
    for rule in grammar.productions() {
        if rule.rhs().len() > 2 {
            let mut left_side = rule.lhs().clone();
            let rhs = rule.rhs();
            for tsym in &rhs[..rhs.len() - 2] {
                let new_name = format!("{}{padding}{}", left_side.symbol(), tsym.as_str());
                let new_sym = Nonterminal::new(new_name)?;
                result.push(Production::new(
                    left_side,
                    vec![tsym.clone(), Symbol::Nonterminal(new_sym.clone())],
                ));
                left_side = new_sym;
            }
            let last_two = rhs[rhs.len() - 2..].to_vec();
            result.push(Production::new(left_side, last_two));
        } else {
            result.push(rule.clone());
        }
    }
    Ok(CFG::new(grammar.start().clone(), result))
}

fn sanitize_terminal_for_nonterm(term: &str) -> String {
    let upper = term.to_uppercase();
    let cleaned: String = upper
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '_' | '/' | '^' | '<' | '>' | '-'))
        .collect();
    if cleaned.is_empty() {
        "TERM".to_string()
    } else {
        cleaned
    }
}

fn remove_mixed_rules(grammar: &CFG, padding: &str) -> Result<CFG> {
    let mut result = Vec::new();
    let mut dummy_nonterms: BTreeMap<String, Nonterminal> = BTreeMap::new();

    for rule in grammar.productions() {
        if !rule.is_lexical() || rule.rhs().len() <= 1 {
            result.push(rule.clone());
            continue;
        }
        let mut new_rhs = Vec::with_capacity(rule.rhs().len());
        for item in rule.rhs() {
            match item {
                Symbol::Nonterminal(_) => new_rhs.push(item.clone()),
                Symbol::Terminal(term) => {
                    let dummy = if let Some(existing) = dummy_nonterms.get(term) {
                        existing.clone()
                    } else {
                        let sanitized = sanitize_terminal_for_nonterm(term);
                        let sym = Nonterminal::new(format!("{sanitized}{padding}{sanitized}"))?;
                        dummy_nonterms.insert(term.clone(), sym.clone());
                        sym
                    };
                    new_rhs.push(Symbol::Nonterminal(dummy.clone()));
                    result.push(Production::new(dummy, vec![Symbol::Terminal(term.clone())]));
                }
            }
        }
        result.push(Production::new(rule.lhs().clone(), new_rhs));
    }

    Ok(CFG::new(grammar.start().clone(), result))
}

fn remove_unitary_rules(grammar: &CFG) -> CFG {
    let mut result = Vec::new();
    let mut unitary = VecDeque::new();

    for rule in grammar.productions() {
        if rule.len() == 1 && rule.is_nonlexical() {
            unitary.push_back(rule.clone());
        } else {
            result.push(rule.clone());
        }
    }

    // Track expanded (lhs, rhs_nonterm) pairs so unit-rule cycles (A -> B, B -> A)
    // terminate in finite time (CWE-835 / CWE-400 guard).
    let mut seen: BTreeSet<(Nonterminal, Nonterminal)> = BTreeSet::new();
    while let Some(rule) = unitary.pop_front() {
        let Some(Symbol::Nonterminal(target)) = rule.rhs().first() else {
            continue;
        };
        let key = (rule.lhs().clone(), target.clone());
        if !seen.insert(key) {
            continue;
        }
        for item in grammar.productions_for_lhs(target) {
            let new_rule = Production::new(rule.lhs().clone(), item.rhs().to_vec());
            if new_rule.len() != 1 || new_rule.is_lexical() {
                result.push(new_rule);
            } else {
                unitary.push_back(new_rule);
            }
        }
    }

    CFG::new(grammar.start().clone(), result)
}
