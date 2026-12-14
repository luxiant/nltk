//! Deterministic linear-time CCG lexicon parser and [`CCGLexicon`] / [`Token`] structures.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::logic::Expression;
use nltk_resf_infra::{NltkError, Result};

use crate::ccg::api::{CcgCategory, CcgSubst, Direction};
use crate::limits::ParseLimits;

/// Default maximum byte length accepted for a single CCG category string (`100_000`,
/// aligned with upstream `MAX_PARSE_LEN` for GHSA-89p3-fcch-88ph).
pub const DEFAULT_MAX_CCG_CAT_LEN: usize = 100_000;

fn ccg_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("ccg", msg)
}

// DD:DQ-134 — Value-owned Token carrying lexical word, CCG category, and optional logic Expression.
/// A lexical or derived CCG token pairing surface text with its [`CcgCategory`] and optional
/// lambda-calculus [`Expression`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Token {
    /// Surface word or joined phrase text.
    pub word: String,
    /// Syntactic CCG category.
    pub categ: CcgCategory,
    /// Optional semantic lambda-calculus expression.
    pub semantics: Option<Expression>,
}

impl Token {
    /// Construct a new [`Token`].
    pub fn new(word: impl Into<String>, categ: CcgCategory, semantics: Option<Expression>) -> Self {
        Self {
            word: word.into(),
            categ,
            semantics,
        }
    }

    /// Borrow the surface text.
    pub fn word(&self) -> &str {
        &self.word
    }

    /// Borrow the syntactic [`CcgCategory`].
    pub fn categ(&self) -> &CcgCategory {
        &self.categ
    }

    /// Borrow the optional semantic [`Expression`].
    pub fn semantics(&self) -> Option<&Expression> {
        self.semantics.as_ref()
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.semantics {
            Some(sem) => write!(f, "{} {{{sem}}}", self.categ),
            None => fmt::Display::fmt(&self.categ, f),
        }
    }
}

// DD:F-3 — Deterministic BTreeMap-backed CCGLexicon with linear-time parsing and zero global state.
// DD:DQ-134 — Parse CCG lexicons with primitive lists, family definitions, and optional semantics.
/// Deterministic Combinatory Categorial Grammar lexicon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CCGLexicon {
    start: CcgCategory,
    primitives: Vec<String>,
    families: BTreeMap<String, (CcgCategory, Option<usize>)>,
    entries: BTreeMap<String, Vec<Token>>,
}

impl CCGLexicon {
    /// Construct a [`CCGLexicon`] directly from validated parts.
    pub fn new(
        start: impl Into<String>,
        primitives: Vec<String>,
        families: BTreeMap<String, (CcgCategory, Option<usize>)>,
        entries: BTreeMap<String, Vec<Token>>,
    ) -> Self {
        Self {
            start: CcgCategory::primitive(start, Vec::new()),
            primitives,
            families,
            entries,
        }
    }

    /// Parse a [`CCGLexicon`] from string notation using [`ParseLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_string(lex_str: &str, include_semantics: bool) -> Result<Self> {
        Self::from_string_with_limits(lex_str, include_semantics, &ParseLimits::default())
    }

    /// Parse a [`CCGLexicon`] from string notation under explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_string_with_limits(
        lex_str: &str,
        include_semantics: bool,
        limits: &ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let max_depth = limits.max_ccg_cat_depth;
        let mut primitives: Vec<String> = Vec::new();
        let mut known_primitives: BTreeSet<String> = BTreeSet::new();
        let mut families: BTreeMap<String, (CcgCategory, Option<usize>)> = BTreeMap::new();
        let mut entries: BTreeMap<String, Vec<Token>> = BTreeMap::new();
        let mut next_var_id: usize = 0;

        for (line_idx, raw_line) in lex_str.lines().enumerate() {
            let line_no = line_idx + 1;
            let stripped = match raw_line.find('#') {
                Some(idx) => &raw_line[..idx],
                None => raw_line,
            };
            let line = stripped.trim();
            if line.is_empty() {
                continue;
            }

            if let Some(rest) = line.strip_prefix(":-") {
                for prim in rest.split(',') {
                    let p = prim.trim();
                    if p.is_empty() {
                        return Err(ccg_err(format!(
                            "line {line_no}: empty primitive category name in `:-` declaration"
                        )));
                    }
                    primitives.push(p.to_string());
                    known_primitives.insert(p.to_string());
                }
                continue;
            }

            let (ident, sep, rhs) = split_lexicon_line(line, line_no)?;
            let (catstr, semantics_str) = split_rhs(rhs, line_no)?;
            let (cat, var_id) = parse_category(
                catstr,
                &known_primitives,
                &families,
                &mut next_var_id,
                max_depth,
                DEFAULT_MAX_CCG_CAT_LEN,
            )
            .map_err(|err| ccg_err(format!("line {line_no}: {err}")))?;

            if sep == "::" {
                families.insert(ident.to_string(), (cat, var_id));
            } else {
                let semantics = if include_semantics {
                    let Some(sem_inner) = semantics_str else {
                        return Err(ccg_err(format!(
                            "line {line_no}: entry `{ident}` must contain `{{semantics}}` when include_semantics is true"
                        )));
                    };
                    Some(Expression::from_string(sem_inner).map_err(|err| {
                        ccg_err(format!(
                            "line {line_no}: invalid CCG semantics `{{{sem_inner}}}`: {err}"
                        ))
                    })?)
                } else {
                    None
                };
                entries
                    .entry(ident.to_string())
                    .or_default()
                    .push(Token::new(ident, cat, semantics));
            }
        }

        let Some(start) = primitives.first().cloned() else {
            return Err(ccg_err(
                "CCG lexicon defines no primitive start category (`:- S, ...`)",
            ));
        };

        Ok(Self::new(start, primitives, families, entries))
    }

    /// Borrow the target start category.
    pub fn start(&self) -> &CcgCategory {
        &self.start
    }

    /// Borrow all declared primitive category names in declaration order.
    pub fn primitives(&self) -> &[String] {
        &self.primitives
    }

    /// Borrow the lexical entries for `word`, or `None` if `word` is not in the lexicon.
    pub fn categories(&self, word: &str) -> Option<&[Token]> {
        self.entries.get(word).map(Vec::as_slice)
    }

    /// Borrow the full deterministic entries map.
    pub fn entries(&self) -> &BTreeMap<String, Vec<Token>> {
        &self.entries
    }
}

impl fmt::Display for CCGLexicon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (idx, (ident, tokens)) in self.entries.iter().enumerate() {
            if idx > 0 {
                writeln!(f)?;
            }
            write!(f, "{ident} => ")?;
            for (tidx, tok) in tokens.iter().enumerate() {
                if tidx > 0 {
                    f.write_str(" | ")?;
                }
                write!(f, "{tok}")?;
            }
        }
        Ok(())
    }
}

/// Linear-time split of `ident (:: | [-=]+>) rhs`, immune to CWE-1333 ReDoS on long `=`/`-` runs.
fn split_lexicon_line(line: &str, line_no: usize) -> Result<(&str, &str, &str)> {
    let bytes = line.as_bytes();
    let n = bytes.len();

    // Scan linearly for the first valid separator (`::` or `[-=]+>`).
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b':' && i + 1 < n && bytes[i + 1] == b':' {
            let ident = line[..i].trim_end();
            let rhs = line[i + 2..].trim();
            if ident.is_empty() || rhs.is_empty() {
                return Err(ccg_err(format!(
                    "line {line_no}: malformed family definition `{line}`"
                )));
            }
            return Ok((ident, "::", rhs));
        }
        if bytes[i] == b'-' || bytes[i] == b'=' {
            let run_start = i;
            while i < n && (bytes[i] == b'-' || bytes[i] == b'=') {
                i += 1;
            }
            if i < n && bytes[i] == b'>' {
                let ident = line[..run_start].trim_end();
                let sep = &line[run_start..=i];
                let rhs = line[i + 1..].trim();
                if ident.is_empty() || rhs.is_empty() {
                    return Err(ccg_err(format!(
                        "line {line_no}: malformed lexical definition `{line}`"
                    )));
                }
                return Ok((ident, sep, rhs));
            }
            continue;
        }
        i += 1;
    }

    Err(ccg_err(format!(
        "line {line_no}: expected `::` or arrow (`=>`/`->`) separator"
    )))
}

fn split_rhs(rhs: &str, line_no: usize) -> Result<(&str, Option<&str>)> {
    if let Some(open) = rhs.find('{') {
        let Some(close) = rhs[open + 1..].find('}') else {
            return Err(ccg_err(format!(
                "line {line_no}: unterminated `{{semantics}}` block"
            )));
        };
        let abs_close = open + 1 + close;
        let trailing = rhs[abs_close + 1..].trim();
        if !trailing.is_empty() {
            return Err(ccg_err(format!(
                "line {line_no}: unexpected trailing text after semantics block"
            )));
        }
        let cat = rhs[..open].trim();
        let sem = rhs[open + 1..abs_close].trim();
        if cat.is_empty() || sem.is_empty() {
            return Err(ccg_err(format!(
                "line {line_no}: empty category or semantics block"
            )));
        }
        Ok((cat, Some(sem)))
    } else {
        if rhs.contains('}') {
            return Err(ccg_err(format!(
                "line {line_no}: stray `}}` without matching `{{`"
            )));
        }
        let cat = rhs.trim();
        if cat.is_empty() {
            return Err(ccg_err(format!("line {line_no}: empty category on RHS")));
        }
        Ok((cat, None))
    }
}

/// Parse a CCG category string linearly with cursor threading and depth/length caps.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn parse_category(
    input: &str,
    known_primitives: &BTreeSet<String>,
    families: &BTreeMap<String, (CcgCategory, Option<usize>)>,
    next_var_id: &mut usize,
    max_depth: usize,
    max_len: usize,
) -> Result<(CcgCategory, Option<usize>)> {
    if input.len() > max_len {
        return Err(ccg_err(format!(
            "CCG category length ({}) exceeds max_len ({max_len})",
            input.len()
        )));
    }
    if input.chars().any(|c| c == '\n' || c == '\r') {
        return Err(ccg_err("CCG category cannot contain line breaks"));
    }
    let mut local_var: Option<usize> = None;
    let mut pos = 0usize;
    let cat = parse_cat_slice(
        input,
        &mut pos,
        known_primitives,
        families,
        next_var_id,
        &mut local_var,
        0,
        max_depth,
    )?;
    if pos != input.len() {
        return Err(ccg_err(format!(
            "unexpected trailing token `{}` in CCG category",
            &input[pos..]
        )));
    }
    Ok((cat, local_var))
}

#[allow(clippy::too_many_arguments)]
fn parse_cat_slice(
    input: &str,
    pos: &mut usize,
    known_primitives: &BTreeSet<String>,
    families: &BTreeMap<String, (CcgCategory, Option<usize>)>,
    next_var_id: &mut usize,
    local_var: &mut Option<usize>,
    depth: usize,
    max_depth: usize,
) -> Result<CcgCategory> {
    if depth > max_depth {
        return Err(ccg_err(format!(
            "CCG category nesting depth exceeds max_ccg_cat_depth ({max_depth})"
        )));
    }

    let mut res = parse_atom(
        input,
        pos,
        known_primitives,
        families,
        next_var_id,
        local_var,
        depth,
        max_depth,
    )?;

    let bytes = input.as_bytes();
    while *pos < bytes.len() {
        let ch = bytes[*pos];
        if ch == b')' {
            break;
        }
        if ch != b'/' && ch != b'\\' {
            return Err(ccg_err(format!(
                "expected `/` or `\\` at offset {} in `{input}`",
                *pos
            )));
        }
        let slash = ch as char;
        *pos += 1;
        let mod_start = *pos;
        let mut mod_count = 0usize;
        while *pos < bytes.len() && mod_count < 2 && matches!(bytes[*pos], b'.' | b',' | b'_') {
            if bytes[*pos] == b'_' && *pos > mod_start {
                return Err(ccg_err(format!(
                    "invalid consecutive CCG modality at offset {} in `{input}`",
                    *pos
                )));
            }
            if *pos > mod_start && bytes[mod_start] == b'_' {
                return Err(ccg_err(format!(
                    "invalid consecutive CCG modality at offset {} in `{input}`",
                    *pos
                )));
            }
            *pos += 1;
            mod_count += 1;
        }
        let restrs = &input[mod_start..*pos];
        let dir = Direction::new(slash, restrs)?;
        let arg = parse_atom(
            input,
            pos,
            known_primitives,
            families,
            next_var_id,
            local_var,
            depth,
            max_depth,
        )?;
        res = CcgCategory::functional(res, arg, dir);
        if res.depth() > max_depth {
            return Err(ccg_err(format!(
                "CCG category depth exceeds max_ccg_cat_depth ({max_depth})"
            )));
        }
    }

    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn parse_atom(
    input: &str,
    pos: &mut usize,
    known_primitives: &BTreeSet<String>,
    families: &BTreeMap<String, (CcgCategory, Option<usize>)>,
    next_var_id: &mut usize,
    local_var: &mut Option<usize>,
    depth: usize,
    max_depth: usize,
) -> Result<CcgCategory> {
    let bytes = input.as_bytes();
    if *pos >= bytes.len() {
        return Err(ccg_err(format!(
            "unexpected end of CCG category at offset {}",
            *pos
        )));
    }
    if bytes[*pos] == b'(' {
        *pos += 1;
        let inner = parse_cat_slice(
            input,
            pos,
            known_primitives,
            families,
            next_var_id,
            local_var,
            depth + 1,
            max_depth,
        )?;
        if *pos >= bytes.len() || bytes[*pos] != b')' {
            return Err(ccg_err(format!(
                "unmatched `(` in CCG category starting near offset {}",
                *pos
            )));
        }
        *pos += 1;
        return Ok(inner);
    }

    let name_start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_alphabetic() {
        *pos += 1;
    }
    if *pos == name_start {
        return Err(ccg_err(format!(
            "expected primitive or family category name at offset {}",
            *pos
        )));
    }
    let name = &input[name_start..*pos];

    let mut subscripts: Option<Vec<String>> = None;
    if *pos < bytes.len() && bytes[*pos] == b'[' {
        *pos += 1;
        let sub_start = *pos;
        while *pos < bytes.len() && (bytes[*pos].is_ascii_alphabetic() || bytes[*pos] == b',') {
            *pos += 1;
        }
        if *pos >= bytes.len() || bytes[*pos] != b']' || *pos == sub_start {
            return Err(ccg_err(format!(
                "malformed subscript bracket on category `{name}`"
            )));
        }
        let sub_str = &input[sub_start..*pos];
        *pos += 1;
        subscripts = Some(sub_str.split(',').map(ToOwned::to_owned).collect());
    }

    if name == "var" && subscripts.is_none() {
        let vid = match *local_var {
            Some(existing) => existing,
            None => {
                let id = *next_var_id;
                *next_var_id += 1;
                *local_var = Some(id);
                id
            }
        };
        return Ok(CcgCategory::var(vid, false));
    }

    if let Some((fam_cat, fam_var)) = families.get(name) {
        let mut cat = fam_cat.clone();
        if let Some(fv) = fam_var {
            match *local_var {
                None => *local_var = Some(*fv),
                Some(lv) => {
                    let sub = [CcgSubst::Var(*fv, CcgCategory::var(lv, false))];
                    cat = cat.substitute(&sub, max_depth)?;
                }
            }
        }
        return Ok(cat);
    }

    if known_primitives.contains(name) {
        return Ok(CcgCategory::primitive(name, subscripts.unwrap_or_default()));
    }

    Err(ccg_err(format!(
        "category `{name}` is neither a declared family nor a primitive category"
    )))
}
