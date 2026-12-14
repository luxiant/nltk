//! Hand-written parsers for CFG, PCFG, FeatureGrammar, and DependencyGrammar text formats.

use nltk_resf_infra::{NltkError, Result};

use crate::featstruct::{FeatStruct, FeatStructParseConfig};

use super::{
    DEFAULT_MAX_DEP_TOKEN_LEN, DependencyProduction, FeatureProduction, FeatureSymbol,
    GrammarParseConfig, Nonterminal, ProbabilisticProduction, Production, Symbol,
};

fn grammar_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("grammar", msg)
}

/// Preprocess raw grammar text by enforcing per-line length bounds, joining trailing-`\`
/// continuation lines, stripping comments outside quotes/angle brackets, and skipping blanks.
fn preprocess_lines(input: &str, config: &GrammarParseConfig) -> Result<Vec<(usize, String)>> {
    let mut logical_lines: Vec<(usize, String)> = Vec::new();
    let mut current = String::new();
    let mut start_line = 0usize;

    for (idx, raw) in input.lines().enumerate() {
        let line_no = idx + 1;
        if raw.len() > config.max_line_len() {
            return Err(grammar_err(format!(
                "grammar line {line_no} exceeds maximum line length ({})",
                config.max_line_len()
            )));
        }

        let trimmed = strip_comment(raw).trim();
        if current.is_empty() {
            if trimmed.is_empty() {
                continue;
            }
            start_line = line_no;
        }

        if let Some(without_bs) = trimmed.strip_suffix('\\') {
            current.push_str(without_bs.trim_end());
            current.push(' ');
            if current.len() > config.max_line_len() {
                return Err(grammar_err(format!(
                    "continued grammar line starting at {start_line} exceeds maximum line length ({})",
                    config.max_line_len()
                )));
            }
        } else {
            current.push_str(trimmed);
            let finished = std::mem::take(&mut current);
            let finished_trimmed = finished.trim().to_string();
            if !finished_trimmed.is_empty() {
                logical_lines.push((start_line, finished_trimmed));
            }
        }
    }

    if !current.trim().is_empty() {
        logical_lines.push((start_line, current.trim().to_string()));
    }

    Ok(logical_lines)
}

/// Strip `#` comment suffixes outside quoted strings and `<...>` logic expressions.
fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut in_angle = false;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
        } else if in_angle {
            if b == b'>' && (i == 0 || !matches!(bytes[i - 1], b'-' | b'=')) {
                in_angle = false;
            }
        } else {
            match b {
                b'\'' | b'"' => in_quote = Some(b),
                b'<' => in_angle = true,
                b'#' => return &line[..i],
                _ => {}
            }
        }
        i += 1;
    }
    line
}

fn is_standard_nonterm_first(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '/')
}

fn is_standard_nonterm_rest(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '/' | '^' | '<' | '>' | '-')
}

fn parse_standard_nonterm(s: &str, pos: &mut usize) -> Result<Nonterminal> {
    let rest = &s[*pos..];
    let mut chars = rest.char_indices();
    let Some((_, first)) = chars.next() else {
        return Err(grammar_err(format!(
            "expected nonterminal at byte offset {}",
            *pos
        )));
    };
    if !is_standard_nonterm_first(first) {
        return Err(grammar_err(format!(
            "invalid nonterminal start `{first}` at byte offset {}",
            *pos
        )));
    }
    let mut end = first.len_utf8();
    for (idx, ch) in chars {
        if is_standard_nonterm_rest(ch) {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    // Do not swallow trailing `->` arrow when no space separates `LHS->RHS`.
    let candidate = &rest[..end];
    let trimmed_end = if let Some(arrow_pos) = candidate.find("->") {
        arrow_pos
    } else {
        end
    };
    if trimmed_end == 0 {
        return Err(grammar_err(format!(
            "expected nonterminal before `->` at byte offset {}",
            *pos
        )));
    }
    let sym = rest[..trimmed_end].to_string();
    *pos += trimmed_end;
    Nonterminal::new(sym)
}

fn skip_ws(s: &str, pos: &mut usize) {
    while let Some(c) = s[*pos..].chars().next() {
        if c.is_ascii_whitespace() {
            *pos += c.len_utf8();
        } else {
            break;
        }
    }
}

fn parse_quoted_terminal(s: &str, pos: &mut usize, max_len: Option<usize>) -> Result<String> {
    let bytes = s.as_bytes();
    let quote = *bytes
        .get(*pos)
        .ok_or_else(|| grammar_err("unexpected end of quoted terminal"))?;
    if quote != b'\'' && quote != b'"' {
        return Err(grammar_err(format!(
            "expected quoted terminal at byte offset {}",
            *pos
        )));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'\\' {
            *pos += 1;
            let Some(esc) = s[*pos..].chars().next() else {
                return Err(grammar_err(
                    "unterminated escape sequence in quoted terminal",
                ));
            };
            *pos += esc.len_utf8();
            match esc {
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else if b == quote {
            *pos += 1;
            if let Some(limit) = max_len
                && out.len() > limit
            {
                return Err(grammar_err(format!(
                    "quoted token length {} exceeds maximum allowed ({limit})",
                    out.len()
                )));
            }
            return Ok(out);
        } else if let Some(ch) = s[*pos..].chars().next() {
            out.push(ch);
            *pos += ch.len_utf8();
        } else {
            break;
        }
        if let Some(limit) = max_len
            && out.len() > limit
        {
            return Err(grammar_err(format!(
                "quoted token length exceeds maximum allowed ({limit})"
            )));
        }
    }
    Err(grammar_err("unterminated quoted terminal string"))
}

pub(super) fn parse_cfg(
    input: &str,
    config: &GrammarParseConfig,
) -> Result<(Nonterminal, Vec<Production>)> {
    let lines = preprocess_lines(input, config)?;
    let mut start: Option<Nonterminal> = None;
    let mut productions = Vec::new();

    for (line_no, line) in lines {
        if let Some(directive) = line.strip_prefix('%') {
            let trimmed = directive.trim();
            if let Some(rest) = trimmed.strip_prefix("start") {
                let mut pos = 0usize;
                let rest = rest.trim();
                let nt = parse_standard_nonterm(rest, &mut pos).map_err(|err| {
                    grammar_err(format!(
                        "invalid `% start` directive on line {line_no}: {err}"
                    ))
                })?;
                skip_ws(rest, &mut pos);
                if pos != rest.len() {
                    return Err(grammar_err(format!(
                        "unexpected trailing tokens in `% start` directive on line {line_no}"
                    )));
                }
                start = Some(nt);
                continue;
            }
            return Err(grammar_err(format!(
                "unknown grammar directive `%{trimmed}` on line {line_no}"
            )));
        }

        let prods = parse_cfg_line(&line, line_no)?;
        if productions.len() + prods.len() > config.max_productions() {
            return Err(grammar_err(format!(
                "grammar exceeds maximum production count ({})",
                config.max_productions()
            )));
        }
        productions.extend(prods);
    }

    let start_sym = match start {
        Some(s) => s,
        None => productions
            .first()
            .map(|p| p.lhs().clone())
            .ok_or_else(|| {
                grammar_err("grammar contains no productions and no `% start` directive")
            })?,
    };
    Ok((start_sym, productions))
}

fn parse_cfg_line(line: &str, line_no: usize) -> Result<Vec<Production>> {
    let mut pos = 0usize;
    skip_ws(line, &mut pos);
    let lhs = parse_standard_nonterm(line, &mut pos)
        .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
    skip_ws(line, &mut pos);
    if !line[pos..].starts_with("->") {
        return Err(grammar_err(format!(
            "line {line_no}: expected `->` after left-hand side `{lhs}`"
        )));
    }
    pos += 2;

    let mut result = Vec::new();
    let mut current_rhs: Vec<Symbol> = Vec::new();

    loop {
        skip_ws(line, &mut pos);
        if pos >= line.len() {
            result.push(Production::new(lhs.clone(), current_rhs));
            break;
        }
        let rest = &line[pos..];
        if rest.starts_with('|') {
            result.push(Production::new(
                lhs.clone(),
                std::mem::take(&mut current_rhs),
            ));
            pos += 1;
            continue;
        }
        if rest.starts_with('\'') || rest.starts_with('"') {
            let term = parse_quoted_terminal(line, &mut pos, None)
                .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
            current_rhs.push(Symbol::Terminal(term));
        } else {
            let nt = parse_standard_nonterm(line, &mut pos)
                .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
            current_rhs.push(Symbol::Nonterminal(nt));
        }
    }

    Ok(result)
}

pub(super) fn parse_pcfg(
    input: &str,
    config: &GrammarParseConfig,
) -> Result<(Nonterminal, Vec<ProbabilisticProduction>)> {
    let lines = preprocess_lines(input, config)?;
    let mut start: Option<Nonterminal> = None;
    let mut productions = Vec::new();

    for (line_no, line) in lines {
        if let Some(directive) = line.strip_prefix('%') {
            let trimmed = directive.trim();
            if let Some(rest) = trimmed.strip_prefix("start") {
                let mut pos = 0usize;
                let rest = rest.trim();
                let nt = parse_standard_nonterm(rest, &mut pos).map_err(|err| {
                    grammar_err(format!(
                        "invalid `% start` directive on line {line_no}: {err}"
                    ))
                })?;
                skip_ws(rest, &mut pos);
                if pos != rest.len() {
                    return Err(grammar_err(format!(
                        "unexpected trailing tokens in `% start` directive on line {line_no}"
                    )));
                }
                start = Some(nt);
                continue;
            }
            return Err(grammar_err(format!(
                "unknown grammar directive `%{trimmed}` on line {line_no}"
            )));
        }

        let prods = parse_pcfg_line(&line, line_no)?;
        if productions.len() + prods.len() > config.max_productions() {
            return Err(grammar_err(format!(
                "grammar exceeds maximum production count ({})",
                config.max_productions()
            )));
        }
        productions.extend(prods);
    }

    let start_sym = match start {
        Some(s) => s,
        None => productions
            .first()
            .map(|p| p.lhs().clone())
            .ok_or_else(|| {
                grammar_err("PCFG contains no productions and no `% start` directive")
            })?,
    };
    Ok((start_sym, productions))
}

fn parse_pcfg_line(line: &str, line_no: usize) -> Result<Vec<ProbabilisticProduction>> {
    let mut pos = 0usize;
    skip_ws(line, &mut pos);
    let lhs = parse_standard_nonterm(line, &mut pos)
        .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
    skip_ws(line, &mut pos);
    if !line[pos..].starts_with("->") {
        return Err(grammar_err(format!(
            "line {line_no}: expected `->` after left-hand side `{lhs}`"
        )));
    }
    pos += 2;

    let mut result = Vec::new();
    let mut current_rhs: Vec<Symbol> = Vec::new();
    let mut current_prob: Option<f64> = None;

    loop {
        skip_ws(line, &mut pos);
        if pos >= line.len() {
            let prob = current_prob.ok_or_else(|| {
                grammar_err(format!(
                    "line {line_no}: missing `[prob]` annotation on PCFG production"
                ))
            })?;
            result.push(ProbabilisticProduction::new(
                lhs.clone(),
                current_rhs,
                prob,
            )?);
            break;
        }
        let rest = &line[pos..];
        if rest.starts_with('|') {
            let prob = current_prob.take().ok_or_else(|| {
                grammar_err(format!(
                    "line {line_no}: missing `[prob]` annotation before `|` on PCFG production"
                ))
            })?;
            result.push(ProbabilisticProduction::new(
                lhs.clone(),
                std::mem::take(&mut current_rhs),
                prob,
            )?);
            pos += 1;
            continue;
        }
        if rest.starts_with('[') {
            if current_prob.is_some() {
                return Err(grammar_err(format!(
                    "line {line_no}: duplicate probability annotation in PCFG alternative"
                )));
            }
            let close = rest
                .find(']')
                .ok_or_else(|| grammar_err(format!("line {line_no}: unterminated `[prob]`")))?;
            let prob_str = rest[1..close].trim();
            let prob = prob_str.parse::<f64>().map_err(|err| {
                grammar_err(format!(
                    "line {line_no}: invalid probability `{prob_str}`: {err}"
                ))
            })?;
            current_prob = Some(prob);
            pos += close + 1;
            continue;
        }
        if current_prob.is_some() {
            return Err(grammar_err(format!(
                "line {line_no}: unexpected symbol after `[prob]` annotation"
            )));
        }
        if rest.starts_with('\'') || rest.starts_with('"') {
            let term = parse_quoted_terminal(line, &mut pos, None)
                .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
            current_rhs.push(Symbol::Terminal(term));
        } else {
            let nt = parse_standard_nonterm(line, &mut pos)
                .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
            current_rhs.push(Symbol::Nonterminal(nt));
        }
    }

    Ok(result)
}

pub(super) fn parse_feature_grammar(
    input: &str,
    config: &GrammarParseConfig,
) -> Result<(FeatStruct, Vec<FeatureProduction>)> {
    let lines = preprocess_lines(input, config)?;
    let fs_config = FeatStructParseConfig::default();
    let mut start: Option<FeatStruct> = None;
    let mut productions = Vec::new();

    for (line_no, line) in lines {
        if let Some(directive) = line.strip_prefix('%') {
            let trimmed = directive.trim();
            if let Some(rest) = trimmed.strip_prefix("start") {
                let fs = FeatStruct::from_string_with_config(rest.trim(), &fs_config).map_err(
                    |err| {
                        grammar_err(format!(
                            "invalid `% start` feature structure on line {line_no}: {err}"
                        ))
                    },
                )?;
                start = Some(fs);
                continue;
            }
            return Err(grammar_err(format!(
                "unknown grammar directive `%{trimmed}` on line {line_no}"
            )));
        }

        let prods = parse_feature_line(&line, line_no, &fs_config)?;
        if productions.len() + prods.len() > config.max_productions() {
            return Err(grammar_err(format!(
                "feature grammar exceeds maximum production count ({})",
                config.max_productions()
            )));
        }
        productions.extend(prods);
    }

    let start_sym = match start {
        Some(s) => s,
        None => productions
            .first()
            .map(|p| p.lhs().clone())
            .ok_or_else(|| {
                grammar_err("feature grammar contains no productions and no `% start` directive")
            })?,
    };
    Ok((start_sym, productions))
}

/// Find the top-level `->` separating LHS from RHS in a feature grammar rule
/// (ignoring `->` inside `[...]`, `<...>`, or quoted strings).
fn find_top_level_arrow(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut in_angle = false;

    while i + 1 < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
        } else if in_angle {
            if b == b'>' && (i == 0 || !matches!(bytes[i - 1], b'-' | b'=')) {
                in_angle = false;
            }
        } else {
            match b {
                b'\'' | b'"' => in_quote = Some(b),
                b'<' => in_angle = true,
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'-' if bracket_depth == 0 && bytes[i + 1] == b'>' => {
                    return Some(i);
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Split a feature grammar RHS on top-level `|` separators (ignoring `|` inside `[...]`,
/// `<...>`, or quoted strings).
fn split_top_level_alternatives(rhs: &str) -> Vec<&str> {
    let bytes = rhs.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut in_angle = false;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
        } else if in_angle {
            if b == b'>' && (i == 0 || !matches!(bytes[i - 1], b'-' | b'=')) {
                in_angle = false;
            }
        } else {
            match b {
                b'\'' | b'"' => in_quote = Some(b),
                b'<' => in_angle = true,
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'|' if bracket_depth == 0 => {
                    parts.push(rhs[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    parts.push(rhs[start..].trim());
    parts
}

/// Split a single feature grammar alternative into top-level tokens (quoted terminals or
/// feature structure expressions such as `NP[NUM=?n]/VP[+fin]`).
fn split_feature_rhs_symbols(alt: &str, line_no: usize) -> Result<Vec<FeatureSymbol>> {
    let fs_config = FeatStructParseConfig::default();
    let mut symbols = Vec::new();
    let mut pos = 0usize;

    loop {
        skip_ws(alt, &mut pos);
        if pos >= alt.len() {
            break;
        }
        let rest = &alt[pos..];
        if rest.starts_with('\'') || rest.starts_with('"') {
            let term = parse_quoted_terminal(alt, &mut pos, None)
                .map_err(|err| grammar_err(format!("line {line_no}: {err}")))?;
            symbols.push(FeatureSymbol::Terminal(term));
            continue;
        }

        // Scan one feature structure token until top-level whitespace.
        let start = pos;
        let bytes = alt.as_bytes();
        let mut bracket_depth = 0usize;
        let mut paren_depth = 0usize;
        let mut in_quote: Option<u8> = None;
        let mut in_angle = false;

        while pos < bytes.len() {
            let b = bytes[pos];
            if let Some(q) = in_quote {
                if b == b'\\' && pos + 1 < bytes.len() {
                    pos += 2;
                    continue;
                }
                if b == q {
                    in_quote = None;
                }
            } else if in_angle {
                if b == b'>' && (pos == start || !matches!(bytes[pos - 1], b'-' | b'=')) {
                    in_angle = false;
                }
            } else {
                match b {
                    b'\'' | b'"' => in_quote = Some(b),
                    b'<' => in_angle = true,
                    b'[' => bracket_depth += 1,
                    b']' => bracket_depth = bracket_depth.saturating_sub(1),
                    b'(' => paren_depth += 1,
                    b')' => paren_depth = paren_depth.saturating_sub(1),
                    _ if b.is_ascii_whitespace() && bracket_depth == 0 && paren_depth == 0 => {
                        break;
                    }
                    _ => {}
                }
            }
            pos += 1;
        }

        let token = &alt[start..pos];
        let fs = FeatStruct::from_string_with_config(token, &fs_config).map_err(|err| {
            grammar_err(format!(
                "line {line_no}: invalid feature nonterminal `{token}`: {err}"
            ))
        })?;
        symbols.push(FeatureSymbol::Nonterminal(fs));
    }

    Ok(symbols)
}

fn parse_feature_line(
    line: &str,
    line_no: usize,
    fs_config: &FeatStructParseConfig,
) -> Result<Vec<FeatureProduction>> {
    let Some(arrow_pos) = find_top_level_arrow(line) else {
        return Err(grammar_err(format!(
            "line {line_no}: expected `->` in feature grammar production"
        )));
    };
    let lhs_str = line[..arrow_pos].trim();
    let rhs_str = line[arrow_pos + 2..].trim();
    let lhs = FeatStruct::from_string_with_config(lhs_str, fs_config).map_err(|err| {
        grammar_err(format!(
            "line {line_no}: invalid feature grammar LHS `{lhs_str}`: {err}"
        ))
    })?;

    let mut productions = Vec::new();
    for alt in split_top_level_alternatives(rhs_str) {
        let rhs = split_feature_rhs_symbols(alt, line_no)?;
        productions.push(FeatureProduction::new(lhs.clone(), rhs));
    }
    Ok(productions)
}

pub(super) fn parse_dependency_grammar(
    input: &str,
    config: &GrammarParseConfig,
) -> Result<Vec<DependencyProduction>> {
    let lines = preprocess_lines(input, config)?;
    let mut productions = Vec::new();

    for (line_no, line) in lines {
        let mut pos = 0usize;
        skip_ws(&line, &mut pos);
        let head = parse_quoted_terminal(&line, &mut pos, Some(DEFAULT_MAX_DEP_TOKEN_LEN))
            .map_err(|err| {
                grammar_err(format!(
                    "line {line_no}: expected quoted head in dependency rule: {err}"
                ))
            })?;
        skip_ws(&line, &mut pos);

        // Parse arrow `[-=]{1,8}>` matching upstream CWE-407 bounded arrow syntax.
        let arrow_start = pos;
        while let Some(&b) = line.as_bytes().get(pos) {
            if b == b'-' || b == b'=' {
                pos += 1;
            } else {
                break;
            }
        }
        let stem_len = pos - arrow_start;
        if !(1..=8).contains(&stem_len) || line.as_bytes().get(pos) != Some(&b'>') {
            return Err(grammar_err(format!(
                "line {line_no}: expected dependency arrow (`->`, `=>`, up to 8 stem chars)"
            )));
        }
        pos += 1; // consume '>'

        let mut current_mods: Vec<String> = Vec::new();
        loop {
            skip_ws(&line, &mut pos);
            if pos >= line.len() {
                if current_mods.is_empty() {
                    return Err(grammar_err(format!(
                        "line {line_no}: empty modifier alternative in dependency production"
                    )));
                }
                if productions.len() >= config.max_productions() {
                    return Err(grammar_err(format!(
                        "dependency grammar exceeds maximum production count ({})",
                        config.max_productions()
                    )));
                }
                productions.push(DependencyProduction::new(head.clone(), current_mods));
                break;
            }
            if line[pos..].starts_with('|') {
                if current_mods.is_empty() {
                    return Err(grammar_err(format!(
                        "line {line_no}: empty modifier alternative before `|` in dependency production"
                    )));
                }
                if productions.len() >= config.max_productions() {
                    return Err(grammar_err(format!(
                        "dependency grammar exceeds maximum production count ({})",
                        config.max_productions()
                    )));
                }
                productions.push(DependencyProduction::new(
                    head.clone(),
                    std::mem::take(&mut current_mods),
                ));
                pos += 1;
                continue;
            }
            let modifier = parse_quoted_terminal(&line, &mut pos, Some(DEFAULT_MAX_DEP_TOKEN_LEN))
                .map_err(|err| {
                    grammar_err(format!(
                        "line {line_no}: expected quoted modifier in dependency rule: {err}"
                    ))
                })?;
            current_mods.push(modifier);
        }
    }

    Ok(productions)
}
