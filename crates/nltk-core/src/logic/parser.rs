//! Hand-written lexer and bounded recursive-descent parser for [`Expression`] and [`Type`].

use nltk_resf_infra::{NltkError, Result};

use super::{DEFAULT_MAX_LOGIC_DEPTH, Expression, LogicParseConfig, Type, Variable};

// DD:DQ-41 — Implement logic lexer and parser with pure Rust std and zero external crates.
// DD:DQ-42 — Preserve upstream NLTK operator precedence, associativity, and nesting depth bounds.

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Lambda,
    Exists,
    All,
    Iota,
    Not,
    And,
    Or,
    Imp,
    Iff,
    Eq,
    Neq,
    Dot,
    Open,
    Close,
    Comma,
    Ident(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrecedenceContext {
    Lambda,
    Not,
    App,
    Eq,
    Quant,
    And,
    Or,
    Imp,
    Iff,
    Top,
}

impl PrecedenceContext {
    fn level(self) -> u8 {
        match self {
            Self::Lambda => 1,
            Self::Not => 2,
            Self::App => 3,
            Self::Eq => 4,
            Self::Quant => 5,
            Self::And => 6,
            Self::Or => 7,
            Self::Imp => 8,
            Self::Iff => 9,
            Self::Top => 10,
        }
    }

    fn has_priority(op: Self, ctx: Self) -> bool {
        op.level() < ctx.level() || (op == Self::App && op.level() == ctx.level())
    }
}

fn logic_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("logic", msg)
}

fn tokenize(input: &str) -> Result<Vec<(Token, usize)>> {
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Check multi-character symbolic operators first (longest match).
        if input[i..].starts_with("<->") || input[i..].starts_with("<=>") {
            tokens.push((Token::Iff, i));
            i += 3;
            continue;
        }
        if input[i..].starts_with("->") || input[i..].starts_with("=>") {
            tokens.push((Token::Imp, i));
            i += 2;
            continue;
        }
        if input[i..].starts_with("!=") {
            tokens.push((Token::Neq, i));
            i += 2;
            continue;
        }
        if input[i..].starts_with("==") {
            tokens.push((Token::Eq, i));
            i += 2;
            continue;
        }

        // Single-character symbolic operators and punctuation.
        let single = match b {
            b'\\' => Some(Token::Lambda),
            b'-' | b'!' => Some(Token::Not),
            b'&' | b'^' => Some(Token::And),
            b'|' => Some(Token::Or),
            b'=' => Some(Token::Eq),
            b'.' => Some(Token::Dot),
            b'(' => Some(Token::Open),
            b')' => Some(Token::Close),
            b',' => Some(Token::Comma),
            _ => None,
        };
        if let Some(tok) = single {
            tokens.push((tok, i));
            i += 1;
            continue;
        }

        // Identifier or keyword token: collect until whitespace or symbol delimiter.
        let start = i;
        while i < bytes.len() {
            let ch = bytes[i];
            if ch.is_ascii_whitespace()
                || matches!(
                    ch,
                    b'\\' | b'-' | b'!' | b'&' | b'^' | b'|' | b'=' | b'.' | b'(' | b')' | b','
                )
            {
                break;
            }
            if input[i..].starts_with("<->")
                || input[i..].starts_with("<=>")
                || input[i..].starts_with("->")
                || input[i..].starts_with("=>")
            {
                break;
            }
            // Advance by full UTF-8 character boundary.
            if let Some(c) = input[i..].chars().next() {
                i += c.len_utf8();
            } else {
                break;
            }
        }

        let word = &input[start..i];
        if word.is_empty() {
            return Err(logic_err(format!(
                "unexpected character at byte offset {start} in logical expression"
            )));
        }
        let tok = match word {
            "exists" | "exist" | "some" => Token::Exists,
            "all" | "forall" => Token::All,
            "iota" => Token::Iota,
            "not" => Token::Not,
            "and" => Token::And,
            "or" => Token::Or,
            "implies" => Token::Imp,
            "iff" => Token::Iff,
            _ => Token::Ident(word.to_string()),
        };
        tokens.push((tok, start));
    }

    Ok(tokens)
}

struct Parser<'a> {
    tokens: Vec<(Token, usize)>,
    pos: usize,
    depth: usize,
    nodes: usize,
    config: &'a LogicParseConfig,
}

impl<'a> Parser<'a> {
    fn new(tokens: Vec<(Token, usize)>, config: &'a LogicParseConfig) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            nodes: 0,
            config,
        }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos).map(|(tok, _)| tok)
    }

    fn next_token(&mut self) -> Result<(Token, usize)> {
        if let Some(pair) = self.tokens.get(self.pos).cloned() {
            self.pos += 1;
            Ok(pair)
        } else {
            Err(logic_err("unexpected end of logical expression"))
        }
    }

    fn count_node(&mut self) -> Result<()> {
        self.nodes += 1;
        if self.nodes > self.config.max_nodes() {
            return Err(logic_err(format!(
                "logical expression exceeds maximum node count ({})",
                self.config.max_nodes()
            )));
        }
        Ok(())
    }

    fn parse_expr(&mut self, ctx: PrecedenceContext) -> Result<Expression> {
        self.depth += 1;
        if self.depth > self.config.max_depth() {
            self.depth -= 1;
            return Err(logic_err(format!(
                "logical expression exceeds maximum nesting depth ({})",
                self.config.max_depth()
            )));
        }

        let res = self.parse_expr_inner(ctx);
        self.depth -= 1;
        res
    }

    fn parse_expr_inner(&mut self, ctx: PrecedenceContext) -> Result<Expression> {
        let (tok, offset) = self.next_token()?;
        let accum = match tok {
            Token::Ident(name) => self.handle_variable(name, offset)?,
            Token::Not => {
                let inner = self.parse_expr(PrecedenceContext::Not)?;
                self.count_node()?;
                Expression::Negated(Box::new(inner))
            }
            Token::Lambda => self.handle_binder(BinderKind::Lambda, PrecedenceContext::Lambda)?,
            Token::Exists => self.handle_binder(BinderKind::Exists, PrecedenceContext::Quant)?,
            Token::All => self.handle_binder(BinderKind::All, PrecedenceContext::Quant)?,
            Token::Iota => self.handle_binder(BinderKind::Iota, PrecedenceContext::Quant)?,
            Token::Open => {
                let inner = self.parse_expr(PrecedenceContext::Top)?;
                self.expect_close()?;
                inner
            }
            other => {
                return Err(logic_err(format!(
                    "unexpected token `{other:?}` at byte offset {offset}"
                )));
            }
        };

        self.attempt_adjuncts(accum, ctx)
    }

    fn handle_variable(&mut self, name: String, offset: usize) -> Result<Expression> {
        let var = Variable::new(name)?;
        self.count_node()?;
        let mut accum = Expression::from_variable(var);

        if matches!(self.peek(), Some(Token::Open)) {
            if matches!(
                accum,
                Expression::IndividualVariable(_) | Expression::EventVariable(_)
            ) {
                return Err(logic_err(format!(
                    "variable `{accum}` at byte offset {offset} is not a function variable or constant and cannot be applied as a predicate"
                )));
            }
            self.pos += 1; // consume '('
            accum = self.parse_curried_args(accum)?;
        }

        Ok(accum)
    }

    fn parse_curried_args(&mut self, mut func: Expression) -> Result<Expression> {
        let first_arg = self.parse_expr(PrecedenceContext::App)?;
        self.count_node()?;
        func = Expression::Application {
            function: Box::new(func),
            argument: Box::new(first_arg),
        };
        while matches!(self.peek(), Some(Token::Comma)) {
            self.pos += 1;
            let next_arg = self.parse_expr(PrecedenceContext::App)?;
            self.count_node()?;
            func = Expression::Application {
                function: Box::new(func),
                argument: Box::new(next_arg),
            };
        }
        self.expect_close()?;
        Ok(func)
    }

    fn expect_close(&mut self) -> Result<()> {
        match self.next_token()? {
            (Token::Close, _) => Ok(()),
            (other, offset) => Err(logic_err(format!(
                "expected closing parenthesis `)`, found `{other:?}` at byte offset {offset}"
            ))),
        }
    }

    fn next_binder_variable(&mut self, kind: BinderKind) -> Result<Variable> {
        let (tok, offset) = self.next_token()?;
        let name = match tok {
            Token::Ident(name) => name,
            other => {
                return Err(logic_err(format!(
                    "expected variable name after {}, found `{other:?}` at byte offset {offset}",
                    kind.label()
                )));
            }
        };
        let var = Variable::new(name)?;
        if var.is_constant() {
            return Err(logic_err(format!(
                "constant `{var}` at byte offset {offset} may not be {}",
                kind.action_label()
            )));
        }
        Ok(var)
    }

    fn handle_binder(&mut self, kind: BinderKind, op_ctx: PrecedenceContext) -> Result<Expression> {
        let mut vars = vec![self.next_binder_variable(kind)?];
        loop {
            match self.peek() {
                None => {
                    return Err(logic_err(format!(
                        "expected expression body after {} binder",
                        kind.label()
                    )));
                }
                Some(Token::Ident(_)) => {
                    vars.push(self.next_binder_variable(kind)?);
                    if self.depth + vars.len() > self.config.max_depth() {
                        return Err(logic_err(format!(
                            "logical expression exceeds maximum nesting depth ({})",
                            self.config.max_depth()
                        )));
                    }
                }
                _ => break,
            }
        }
        if matches!(self.peek(), Some(Token::Dot)) {
            self.pos += 1;
        }
        let mut body = self.parse_expr(op_ctx)?;
        while let Some(var) = vars.pop() {
            self.count_node()?;
            body = match kind {
                BinderKind::Lambda => Expression::Lambda {
                    variable: var,
                    term: Box::new(body),
                },
                BinderKind::Exists => Expression::Exists {
                    variable: var,
                    term: Box::new(body),
                },
                BinderKind::All => Expression::All {
                    variable: var,
                    term: Box::new(body),
                },
                BinderKind::Iota => Expression::Iota {
                    variable: var,
                    term: Box::new(body),
                },
            };
        }
        Ok(body)
    }

    fn attempt_adjuncts(
        &mut self,
        mut expr: Expression,
        ctx: PrecedenceContext,
    ) -> Result<Expression> {
        let mut chain = 0usize;
        loop {
            let start_pos = self.pos;

            // Application adjunct: `expr(arg1, arg2, ...)`
            if PrecedenceContext::has_priority(PrecedenceContext::App, ctx)
                && matches!(self.peek(), Some(Token::Open))
            {
                if !matches!(
                    expr,
                    Expression::Lambda { .. }
                        | Expression::Application { .. }
                        | Expression::FunctionVariable(_)
                        | Expression::Constant(_)
                ) {
                    return Err(logic_err(format!(
                        "expression `{expr}` is not a lambda, application, or functional predicate and cannot take arguments"
                    )));
                }
                chain += 1;
                if self.depth + chain > self.config.max_depth() {
                    return Err(logic_err(format!(
                        "logical expression exceeds maximum nesting depth ({})",
                        self.config.max_depth()
                    )));
                }
                self.pos += 1; // consume '('
                expr = self.parse_curried_args(expr)?;
            }

            // Equality / inequality adjunct: `a = b`, `a != b`
            if let Some(tok @ (Token::Eq | Token::Neq)) = self.peek().cloned()
                && PrecedenceContext::has_priority(PrecedenceContext::Eq, ctx)
            {
                chain += 1;
                if self.depth + chain > self.config.max_depth() {
                    return Err(logic_err(format!(
                        "logical expression exceeds maximum nesting depth ({})",
                        self.config.max_depth()
                    )));
                }
                self.pos += 1;
                let rhs = self.parse_expr(PrecedenceContext::Eq)?;
                self.count_node()?;
                expr = Expression::Equality {
                    first: Box::new(expr),
                    second: Box::new(rhs),
                };
                if tok == Token::Neq {
                    self.count_node()?;
                    expr = Expression::Negated(Box::new(expr));
                }
            }

            // Boolean binary adjunct loop (bounded against flat CWE-674 chains).
            while let Some(tok) = self.peek().cloned() {
                let op_ctx = match tok {
                    Token::And => Some(PrecedenceContext::And),
                    Token::Or => Some(PrecedenceContext::Or),
                    Token::Imp => Some(PrecedenceContext::Imp),
                    Token::Iff => Some(PrecedenceContext::Iff),
                    _ => None,
                };
                let Some(op_ctx) = op_ctx else {
                    break;
                };
                if !PrecedenceContext::has_priority(op_ctx, ctx) {
                    break;
                }
                chain += 1;
                if self.depth + chain > self.config.max_depth() {
                    return Err(logic_err(format!(
                        "logical expression exceeds maximum nesting depth ({})",
                        self.config.max_depth()
                    )));
                }
                self.pos += 1;
                let rhs = self.parse_expr(op_ctx)?;
                self.count_node()?;
                expr = match tok {
                    Token::And => Expression::And {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    Token::Or => Expression::Or {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    Token::Imp => Expression::Imp {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    Token::Iff => Expression::Iff {
                        first: Box::new(expr),
                        second: Box::new(rhs),
                    },
                    _ => {
                        return Err(logic_err("unexpected internal boolean operator state"));
                    }
                };
            }

            if self.pos == start_pos {
                break;
            }
        }
        Ok(expr)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinderKind {
    Lambda,
    Exists,
    All,
    Iota,
}

impl BinderKind {
    fn label(self) -> &'static str {
        match self {
            Self::Lambda => "lambda",
            Self::Exists => "exists",
            Self::All => "all",
            Self::Iota => "iota",
        }
    }

    fn action_label(self) -> &'static str {
        match self {
            Self::Lambda => "abstracted",
            Self::Exists | Self::All | Self::Iota => "quantified",
        }
    }
}

pub(super) fn parse_expression(input: &str, config: &LogicParseConfig) -> Result<Expression> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(logic_err("empty logical expression"));
    }
    let tokens = tokenize(trimmed)?;
    if tokens.is_empty() {
        return Err(logic_err("empty logical expression"));
    }

    let mut parser = Parser::new(tokens, config);
    let expr = parser.parse_expr(PrecedenceContext::Top)?;
    if let Some((tok, offset)) = parser.tokens.get(parser.pos) {
        return Err(logic_err(format!(
            "unexpected trailing token `{tok:?}` at byte offset {offset}"
        )));
    }
    if config.type_check() {
        expr.typecheck(None)?;
    }
    Ok(expr)
}

pub(super) fn parse_type(input: &str) -> Result<Type> {
    let compact: String = input.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if compact.is_empty() {
        return Err(logic_err("empty logic type expression"));
    }
    let bytes = compact.as_bytes();
    let mut pos = 0usize;
    let ty = parse_type_at(bytes, &mut pos, 0)?;
    if pos != bytes.len() {
        return Err(logic_err(format!(
            "unexpected trailing characters in type `{input}`"
        )));
    }
    Ok(ty)
}

fn parse_type_at(bytes: &[u8], pos: &mut usize, depth: usize) -> Result<Type> {
    if depth > DEFAULT_MAX_LOGIC_DEPTH {
        return Err(logic_err(format!(
            "type expression exceeds maximum nesting depth ({DEFAULT_MAX_LOGIC_DEPTH})"
        )));
    }
    let Some(&ch) = bytes.get(*pos) else {
        return Err(logic_err("unexpected end of logic type expression"));
    };
    match ch {
        b'e' => {
            *pos += 1;
            Ok(Type::Entity)
        }
        b't' => {
            *pos += 1;
            Ok(Type::Truth)
        }
        b'v' => {
            *pos += 1;
            Ok(Type::Event)
        }
        b'?' => {
            *pos += 1;
            Ok(Type::Any)
        }
        b'<' => {
            *pos += 1;
            let first = parse_type_at(bytes, pos, depth + 1)?;
            if bytes.get(*pos) != Some(&b',') {
                return Err(logic_err("expected `,` in complex logic type"));
            }
            *pos += 1;
            let second = parse_type_at(bytes, pos, depth + 1)?;
            if bytes.get(*pos) != Some(&b'>') {
                return Err(logic_err("expected `>` closing complex logic type"));
            }
            *pos += 1;
            Ok(Type::Complex {
                first: Box::new(first),
                second: Box::new(second),
            })
        }
        other => Err(logic_err(format!(
            "invalid character `{}` in logic type expression",
            other as char
        ))),
    }
}
