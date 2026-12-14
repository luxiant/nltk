//! Hand-written parser for feature structures (`FeatStruct`, `FeatDict`, `FeatList`).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::logic::{Expression, LogicParseConfig, Variable};

use super::{
    DEFAULT_MAX_FSTRUCT_DEPTH, DEFAULT_MAX_FSTRUCT_NODES, FeatKey, FeatNode, FeatStruct, FeatValue,
    NodeId,
};

// DD:DQ-16 — Provide Default and builder methods on FeatStructParseConfig.
// DD:DQ-44 — Bound feature structure nesting depth and total node count during parsing.
/// Configuration for [`FeatStruct::from_string_with_config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatStructParseConfig {
    max_depth: usize,
    max_nodes: usize,
}

impl Default for FeatStructParseConfig {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_FSTRUCT_DEPTH,
            max_nodes: DEFAULT_MAX_FSTRUCT_NODES,
        }
    }
}

impl FeatStructParseConfig {
    /// Set the maximum allowed bracket nesting depth.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set the maximum allowed arena node count during parsing.
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Return the configured maximum nesting depth.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Return the configured maximum node count.
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }
}

fn fs_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("featstruct", msg)
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    nodes: BTreeMap<NodeId, FeatNode>,
    next_id: usize,
    reentrances: BTreeMap<String, NodeId>,
    depth: usize,
    config: &'a FeatStructParseConfig,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, config: &'a FeatStructParseConfig) -> Self {
        Self {
            input,
            pos: 0,
            nodes: BTreeMap::new(),
            next_id: 0,
            reentrances: BTreeMap::new(),
            depth: 0,
            config,
        }
    }

    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.rest().chars().next() {
            if c.is_ascii_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn alloc_node(&mut self, node: FeatNode) -> Result<NodeId> {
        if self.nodes.len() >= self.config.max_nodes() {
            return Err(fs_err(format!(
                "feature structure exceeds maximum node count ({})",
                self.config.max_nodes()
            )));
        }
        let id = NodeId::new(self.next_id);
        self.next_id += 1;
        self.nodes.insert(id, node);
        Ok(id)
    }

    fn parse_fstruct(&mut self) -> Result<NodeId> {
        self.depth += 1;
        if self.depth > self.config.max_depth() {
            self.depth -= 1;
            return Err(fs_err(format!(
                "feature structure exceeds maximum nesting depth ({})",
                self.config.max_depth()
            )));
        }
        let res = self.parse_fstruct_inner();
        self.depth -= 1;
        res
    }

    fn parse_fstruct_inner(&mut self) -> Result<NodeId> {
        self.skip_ws();

        // Optional reentrance definition tag `(1)`.
        let tag = if self.peek_char() == Some('(') {
            Some(self.parse_reentrance_tag()?)
        } else {
            None
        };

        self.skip_ws();

        // Optional prefix (`*type*` feature), e.g. `NP[...]` or bare `NP` or `?x[...]`.
        let prefix = if self.peek_char() != Some('[') {
            let ident = self.parse_prefix_ident()?;
            Some(ident)
        } else {
            None
        };

        self.skip_ws();

        // Reserve node immediately so self-referential reentrances `(1)[a->(1)]` resolve.
        let id = self.alloc_node(FeatNode::Dict(BTreeMap::new()))?;
        if let Some(tag_name) = tag {
            self.reentrances.insert(tag_name, id);
        }

        if let Some(prefix_str) = prefix {
            let val = if prefix_str.starts_with('?') {
                FeatValue::Variable(Variable::new(prefix_str)?)
            } else {
                FeatValue::String(prefix_str)
            };
            if let Some(FeatNode::Dict(map)) = self.nodes.get_mut(&id) {
                map.insert(FeatKey::Type, val);
            }
        }

        if self.peek_char() == Some('[') {
            self.pos += 1; // consume '['
            self.skip_ws();

            if self.peek_char() == Some(']') {
                self.pos += 1; // empty dict `[]`
            } else if self.looks_like_dict_entry() {
                self.parse_dict_body(id)?;
            } else {
                if self
                    .nodes
                    .get(&id)
                    .is_some_and(|n| matches!(n, FeatNode::Dict(m) if !m.is_empty()))
                {
                    return Err(fs_err("cannot combine prefix type with a feature list"));
                }
                self.nodes.insert(id, FeatNode::List(Vec::new()));
                self.parse_list_body(id)?;
            }
        }

        // Optional trailing `/SLASH` feature.
        self.skip_ws();
        if self.peek_char() == Some('/') {
            self.pos += 1;
            self.skip_ws();
            let slash_val = self.parse_slash_value()?;
            match self.nodes.get_mut(&id) {
                Some(FeatNode::Dict(map)) => {
                    map.insert(FeatKey::Slash, slash_val);
                }
                _ => {
                    return Err(fs_err("slash feature is only valid on a feature dict"));
                }
            }
        }

        Ok(id)
    }

    fn parse_reentrance_tag(&mut self) -> Result<String> {
        if self.peek_char() != Some('(') {
            return Err(fs_err(format!(
                "expected `(` for reentrance tag at byte offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let start = self.pos;
        while let Some(c) = self.peek_char() {
            if c.is_ascii_alphanumeric() || c == '_' {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        let tag = &self.input[start..self.pos];
        if tag.is_empty() {
            return Err(fs_err(format!(
                "expected reentrance identifier at byte offset {start}"
            )));
        }
        if self.peek_char() != Some(')') {
            return Err(fs_err(format!(
                "expected `)` closing reentrance tag at byte offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        Ok(tag.to_string())
    }

    fn parse_prefix_ident(&mut self) -> Result<String> {
        let start = self.pos;
        if self.peek_char() == Some('?') {
            self.pos += 1;
        }
        let name_start = self.pos;
        while let Some(c) = self.peek_char() {
            if c.is_alphanumeric() || matches!(c, '_' | '-' | '\'' | '$') {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == name_start {
            return Err(fs_err(format!(
                "expected `[` or feature structure prefix identifier at byte offset {start}"
            )));
        }
        Ok(self.input[start..self.pos].to_string())
    }

    fn looks_like_dict_entry(&self) -> bool {
        let rest = self.rest();
        if rest.starts_with('+') || rest.starts_with('*') {
            return true;
        }
        // `-name` (boolean false) vs `-123` (negative integer in a FeatList).
        if let Some(after_minus) = rest.strip_prefix('-') {
            if let Some(ch) = after_minus.chars().next()
                && !ch.is_ascii_digit()
                && (ch.is_alphabetic() || ch == '_')
            {
                return true;
            }
            return false;
        }

        // Check if an identifier is followed by `=` or `->`.
        let mut idx = 0usize;
        for c in rest.chars() {
            if c == '-' && rest[idx..].starts_with("->") {
                break;
            }
            if c.is_alphanumeric() || c == '_' || c == '-' {
                idx += c.len_utf8();
            } else {
                break;
            }
        }
        if idx == 0 {
            return false;
        }
        let after = rest[idx..].trim_start();
        after.starts_with('=') || after.starts_with("->")
    }

    fn parse_dict_body(&mut self, id: NodeId) -> Result<()> {
        loop {
            self.skip_ws();
            if self.peek_char() == Some(']') {
                self.pos += 1;
                return Ok(());
            }

            let (key, val) = self.parse_dict_entry()?;
            if let Some(FeatNode::Dict(map)) = self.nodes.get_mut(&id) {
                map.insert(key, val);
            }

            self.skip_ws();
            match self.peek_char() {
                Some(',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek_char() == Some(']') {
                        self.pos += 1;
                        return Ok(());
                    }
                }
                Some(']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(fs_err(format!(
                        "expected `,` or `]` in feature dict at byte offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_dict_entry(&mut self) -> Result<(FeatKey, FeatValue)> {
        self.skip_ws();
        match self.peek_char() {
            Some('+') => {
                self.pos += 1;
                let key = self.parse_feature_key()?;
                Ok((key, FeatValue::Bool(true)))
            }
            Some('-') => {
                self.pos += 1;
                let key = self.parse_feature_key()?;
                Ok((key, FeatValue::Bool(false)))
            }
            _ => {
                let key = self.parse_feature_key()?;
                self.skip_ws();
                if self.rest().starts_with("->") {
                    self.pos += 2;
                    self.skip_ws();
                    let target = self.parse_reentrance_ref()?;
                    Ok((key, FeatValue::Ref(target)))
                } else if self.peek_char() == Some('=') {
                    self.pos += 1;
                    self.skip_ws();
                    let val = if key == FeatKey::Slash {
                        self.parse_slash_value()?
                    } else {
                        self.parse_value()?
                    };
                    Ok((key, val))
                } else {
                    Err(fs_err(format!(
                        "expected `=` or `->` after feature key `{key}` at byte offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_feature_key(&mut self) -> Result<FeatKey> {
        let start = self.pos;
        if self.peek_char() == Some('*') {
            self.pos += 1;
            let name_start = self.pos;
            while let Some(c) = self.peek_char() {
                if c.is_alphanumeric() || c == '_' {
                    self.pos += c.len_utf8();
                } else {
                    break;
                }
            }
            let inner = &self.input[name_start..self.pos];
            if self.peek_char() != Some('*') || inner.is_empty() {
                return Err(fs_err(format!(
                    "malformed special feature key at byte offset {start}"
                )));
            }
            self.pos += 1;
            return match inner {
                "type" => Ok(FeatKey::Type),
                "slash" => Ok(FeatKey::Slash),
                other => Err(fs_err(format!("unsupported special feature `*{other}*`"))),
            };
        }

        while let Some(c) = self.peek_char() {
            if c == '-' && self.rest().starts_with("->") {
                break;
            }
            if c.is_alphanumeric() || c == '_' || c == '-' {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        let name = &self.input[start..self.pos];
        if name.is_empty() {
            return Err(fs_err(format!(
                "expected feature name at byte offset {start}"
            )));
        }
        Ok(FeatKey::Name(name.to_string()))
    }

    fn parse_list_body(&mut self, id: NodeId) -> Result<()> {
        loop {
            self.skip_ws();
            if self.peek_char() == Some(']') {
                self.pos += 1;
                return Ok(());
            }

            let val = if self.rest().starts_with("->") {
                self.pos += 2;
                self.skip_ws();
                FeatValue::Ref(self.parse_reentrance_ref()?)
            } else {
                self.parse_value()?
            };

            if let Some(FeatNode::List(items)) = self.nodes.get_mut(&id) {
                items.push(val);
            }

            self.skip_ws();
            match self.peek_char() {
                Some(',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek_char() == Some(']') {
                        self.pos += 1;
                        return Ok(());
                    }
                }
                Some(']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(fs_err(format!(
                        "expected `,` or `]` in feature list at byte offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_reentrance_ref(&mut self) -> Result<NodeId> {
        let tag = self.parse_reentrance_tag()?;
        self.reentrances
            .get(&tag)
            .copied()
            .ok_or_else(|| fs_err(format!("unbound reentrance identifier `({tag})`")))
    }

    fn parse_slash_value(&mut self) -> Result<FeatValue> {
        self.skip_ws();
        if self.rest().starts_with("->") {
            self.pos += 2;
            self.skip_ws();
            return Ok(FeatValue::Ref(self.parse_reentrance_ref()?));
        }
        if self.rest().starts_with("False")
            && !self
                .rest()
                .chars()
                .nth(5)
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
        {
            self.pos += 5;
            return Ok(FeatValue::Bool(false));
        }
        // In NLTK, slash values like `/VP` or `/a` or `/?x` are coerced to feature structures
        // (`VP[]`, `a[]`, `?x[]`) unless explicitly boolean false.
        let id = self.parse_fstruct()?;
        Ok(FeatValue::Ref(id))
    }

    fn parse_value(&mut self) -> Result<FeatValue> {
        self.skip_ws();
        let Some(ch) = self.peek_char() else {
            return Err(fs_err(format!(
                "expected feature value at byte offset {}",
                self.pos
            )));
        };

        // Reentrance tag starting a nested feature structure: `(1)[...]` or `(1)NP[...]`
        if ch == '(' || ch == '[' {
            let id = self.parse_fstruct()?;
            return Ok(FeatValue::Ref(id));
        }

        // Embedded logic expression: `<...>`
        if ch == '<' {
            return self.parse_logic_expr();
        }

        // Quoted string literal: `'...'` or `"..."` (plus Python raw prefix `r"..."`).
        if ch == '\'' || ch == '"' {
            let s = self.parse_quoted_string(false)?;
            return Ok(FeatValue::String(s));
        }
        if (ch == 'r' || ch == 'R') && matches!(self.rest().as_bytes().get(1), Some(b'\'' | b'"')) {
            self.pos += 1;
            let s = self.parse_quoted_string(true)?;
            return Ok(FeatValue::String(s));
        }

        // Feature variable `?x` (or `?x[...]` / `?x/NP` nested feature struct).
        if ch == '?' {
            let saved = self.pos;
            let ident = self.parse_prefix_ident()?;
            self.skip_ws();
            if matches!(self.peek_char(), Some('[' | '/')) {
                self.pos = saved;
                let id = self.parse_fstruct()?;
                return Ok(FeatValue::Ref(id));
            }
            return Ok(FeatValue::Variable(Variable::new(ident)?));
        }

        // Integer literal `-?\d+` (when not followed by identifier chars).
        if ch.is_ascii_digit()
            || (ch == '-'
                && self
                    .rest()
                    .as_bytes()
                    .get(1)
                    .is_some_and(|b| b.is_ascii_digit()))
        {
            let start = self.pos;
            if ch == '-' {
                self.pos += 1;
            }
            while self.peek_char().is_some_and(|c| c.is_ascii_digit()) {
                self.pos += 1;
            }
            let next_is_ident = self
                .peek_char()
                .is_some_and(|c| c.is_alphabetic() || c == '_');
            if !next_is_ident {
                let num_str = &self.input[start..self.pos];
                let num = num_str.parse::<i64>().map_err(|err| {
                    fs_err(format!("invalid integer feature value `{num_str}`: {err}"))
                })?;
                return Ok(FeatValue::Int(num));
            }
            // Fall back to bare identifier parsing if digits are followed by letters.
            self.pos = start;
        }

        // Bare symbol, boolean/None keyword, or prefixed feature structure `NP[...]` / `NP/VP`.
        let saved = self.pos;
        let sym = self.parse_bare_symbol()?;
        self.skip_ws();
        if matches!(self.peek_char(), Some('[' | '/')) {
            self.pos = saved;
            let id = self.parse_fstruct()?;
            return Ok(FeatValue::Ref(id));
        }

        match sym.as_str() {
            "True" => Ok(FeatValue::Bool(true)),
            "False" => Ok(FeatValue::Bool(false)),
            "None" => Ok(FeatValue::None),
            _ => Ok(FeatValue::String(sym)),
        }
    }

    fn parse_bare_symbol(&mut self) -> Result<String> {
        let start = self.pos;
        while let Some(c) = self.peek_char() {
            if c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '$') {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(fs_err(format!("expected value at byte offset {start}")));
        }
        Ok(self.input[start..self.pos].to_string())
    }

    fn parse_quoted_string(&mut self, raw: bool) -> Result<String> {
        let quote = self
            .peek_char()
            .ok_or_else(|| fs_err("unexpected end of quoted string"))?;
        let triple = self.rest().starts_with("\"\"\"") || self.rest().starts_with("'''");
        let delim = if triple {
            if quote == '"' { "\"\"\"" } else { "'''" }
        } else if quote == '"' {
            "\""
        } else {
            "'"
        };
        self.pos += delim.len();

        let mut out = String::new();
        while !self.rest().is_empty() {
            if self.rest().starts_with(delim) {
                self.pos += delim.len();
                return Ok(out);
            }
            let c = self
                .peek_char()
                .ok_or_else(|| fs_err("unterminated quoted string"))?;
            self.pos += c.len_utf8();
            if !raw && c == '\\' {
                let esc = self
                    .peek_char()
                    .ok_or_else(|| fs_err("unterminated escape sequence in string"))?;
                self.pos += esc.len_utf8();
                match esc {
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'x' => {
                        let hex = self.rest().get(0..2).ok_or_else(|| {
                            fs_err("incomplete \\xHH escape sequence in feature string")
                        })?;
                        let byte = u8::from_str_radix(hex, 16).map_err(|err| {
                            fs_err(format!("invalid hex escape `\\x{hex}`: {err}"))
                        })?;
                        self.pos += 2;
                        out.push(byte as char);
                    }
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push(c);
            }
        }
        Err(fs_err("unterminated quoted string in feature structure"))
    }

    fn parse_logic_expr(&mut self) -> Result<FeatValue> {
        // Consume leading '<'.
        self.pos += 1;
        let start = self.pos;
        let bytes = self.input.as_bytes();
        let mut end = None;

        while self.pos < bytes.len() {
            if bytes[self.pos] == b'>' {
                // Do not treat `->`, `<->`, `=>`, `<=>` as closing `>`.
                let prev = if self.pos > start {
                    Some(bytes[self.pos - 1])
                } else {
                    None
                };
                if !matches!(prev, Some(b'-' | b'=')) {
                    end = Some(self.pos);
                    self.pos += 1;
                    break;
                }
            }
            if let Some(c) = self.rest().chars().next() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }

        let Some(end_pos) = end else {
            return Err(fs_err(
                "unterminated `<...>` logical expression in feature structure",
            ));
        };
        let raw_expr = self.input[start..end_pos].trim();
        let normalized = rewrite_legacy_app(raw_expr);
        let expr = Expression::from_string_with_config(&normalized, &LogicParseConfig::default())
            .map_err(|err| fs_err(format!("invalid embedded logical expression: {err}")))?;
        Ok(FeatValue::Expression(expr))
    }
}

/// Rewrite legacy NLTK `<app(?x, ?y)>` syntax into `(?x)(?y)` before logic parsing.
fn rewrite_legacy_app(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some(inner) = trimmed
        .strip_prefix("app(")
        .and_then(|s| s.strip_suffix(')'))
    else {
        return trimmed.to_string();
    };
    let mut depth = 0usize;
    let mut split_at = None;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                if split_at.is_some() {
                    return trimmed.to_string();
                }
                split_at = Some(idx);
            }
            _ => {}
        }
    }
    let Some(comma) = split_at else {
        return trimmed.to_string();
    };
    let lhs = rewrite_legacy_app(inner[..comma].trim());
    let rhs = rewrite_legacy_app(inner[comma + 1..].trim());
    format!("{lhs}({rhs})")
}

pub(super) fn parse_featstruct(input: &str, config: &FeatStructParseConfig) -> Result<FeatStruct> {
    let mut parser = Parser::new(input, config);
    let root = parser.parse_fstruct()?;
    parser.skip_ws();
    if !parser.rest().is_empty() {
        return Err(fs_err(format!(
            "unexpected trailing characters `{}` at byte offset {}",
            parser.rest(),
            parser.pos
        )));
    }
    Ok(FeatStruct::from_parts(root, parser.nodes))
}
