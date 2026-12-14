//! Block readers, streaming error-propagating block iterator, and `LazySequence`-backed `CorpusView`.

use std::io::BufRead;
use std::marker::PhantomData;
use std::sync::Arc;

use nltk_resf_infra::collections::LazySequence;
use nltk_resf_infra::redos::BoundedRegex;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::tokenize::{TokenizerI, WordPunctTokenizer};

use crate::limits::{CorpusLimits, DEFAULT_CORPUS_MAX_LINE_BYTES};

/// Read one line from `reader` while enforcing `max_line_bytes`.
pub(crate) fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_line_bytes: usize,
) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let mut total = 0usize;
    loop {
        let available = reader
            .fill_buf()
            .map_err(|err| NltkError::io("reading corpus line", err))?;
        if available.is_empty() {
            if total == 0 {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            total = total.saturating_add(take);
            if total > max_line_bytes {
                return Err(NltkError::invalid_argument(
                    "max_line_bytes",
                    format!("corpus line length exceeds maximum allowed ({max_line_bytes} bytes)"),
                ));
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        } else {
            let take = available.len();
            total = total.saturating_add(take);
            if total > max_line_bytes {
                return Err(NltkError::invalid_argument(
                    "max_line_bytes",
                    format!("corpus line length exceeds maximum allowed ({max_line_bytes} bytes)"),
                ));
            }
            buf.extend_from_slice(available);
            reader.consume(take);
        }
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|err| NltkError::serialization("utf-8", format!("invalid UTF-8 line: {err}")))
}

// DD:DQ-75 — Provide standard blank-line paragraph block reader matching NLTK semantics.
/// Read the next non-empty paragraph block separated by blank lines from `reader`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn read_blankline_block<R: BufRead>(reader: &mut R) -> Result<Vec<String>> {
    read_blankline_block_with_limit(reader, DEFAULT_CORPUS_MAX_LINE_BYTES)
}

/// Read the next blank-line-delimited block enforcing `max_line_bytes`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn read_blankline_block_with_limit<R: BufRead>(
    reader: &mut R,
    max_line_bytes: usize,
) -> Result<Vec<String>> {
    let mut block = String::new();
    loop {
        match read_bounded_line(reader, max_line_bytes)? {
            None => {
                return if block.is_empty() {
                    Ok(Vec::new())
                } else {
                    Ok(vec![block])
                };
            }
            Some(line) => {
                if line.trim().is_empty() {
                    if !block.is_empty() {
                        return Ok(vec![block]);
                    }
                } else {
                    block.push_str(&line);
                }
            }
        }
    }
}

// DD:DQ-75 — Provide 20-line batch block reader stripping trailing `\n`.
/// Read up to 20 lines from `reader`, stripping trailing `\n` (and `\r\n`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn read_line_block<R: BufRead>(reader: &mut R) -> Result<Vec<String>> {
    read_line_block_with_limit(reader, DEFAULT_CORPUS_MAX_LINE_BYTES)
}

/// Read up to 20 lines enforcing `max_line_bytes`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn read_line_block_with_limit<R: BufRead>(
    reader: &mut R,
    max_line_bytes: usize,
) -> Result<Vec<String>> {
    let mut toks = Vec::new();
    for _ in 0..20 {
        match read_bounded_line(reader, max_line_bytes)? {
            None => return Ok(toks),
            Some(line) => {
                let stripped = line.strip_suffix('\n').unwrap_or(&line);
                let stripped = stripped.strip_suffix('\r').unwrap_or(stripped);
                toks.push(stripped.to_owned());
            }
        }
    }
    Ok(toks)
}

// DD:DQ-75 — Provide 20-line whitespace token block reader matching NLTK semantics.
/// Read up to 20 lines from `reader` and split each line on Unicode whitespace.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn read_whitespace_block<R: BufRead>(reader: &mut R) -> Result<Vec<String>> {
    let mut toks = Vec::new();
    for _ in 0..20 {
        match read_bounded_line(reader, DEFAULT_CORPUS_MAX_LINE_BYTES)? {
            None => return Ok(toks),
            Some(line) => {
                toks.extend(line.split_whitespace().map(ToOwned::to_owned));
            }
        }
    }
    Ok(toks)
}

// DD:DQ-75 — Provide 20-line WordPunct token block reader matching NLTK semantics.
/// Read up to 20 lines from `reader` and tokenize each line with [`WordPunctTokenizer`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn read_wordpunct_block<R: BufRead>(reader: &mut R) -> Result<Vec<String>> {
    let tokenizer = WordPunctTokenizer::new();
    let mut toks = Vec::new();
    for _ in 0..20 {
        match read_bounded_line(reader, DEFAULT_CORPUS_MAX_LINE_BYTES)? {
            None => return Ok(toks),
            Some(line) => {
                let line_toks = tokenizer.tokenize(&line)?;
                toks.extend(line_toks);
            }
        }
    }
    Ok(toks)
}

// DD:DQ-75 — Read Penn Treebank tagged-file paragraphs delimited by `======+` lines.
/// Read the next Treebank tagged-format paragraph delimited by a line of 6+ `=` characters.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::Io`], or [`NltkError::Serialization`] if
/// input validation, security/resource limits, or processing constraints fail.
pub fn tagged_treebank_para_block_reader<R: BufRead>(reader: &mut R) -> Result<Vec<String>> {
    let mut para = String::new();
    loop {
        match read_bounded_line(reader, DEFAULT_CORPUS_MAX_LINE_BYTES)? {
            None => {
                return if para.trim().is_empty() {
                    Ok(Vec::new())
                } else {
                    Ok(vec![para])
                };
            }
            Some(line) => {
                let trimmed = line.trim_end();
                if trimmed.len() >= 6 && trimmed.bytes().all(|b| b == b'=') {
                    if !para.trim().is_empty() {
                        return Ok(vec![para]);
                    }
                } else {
                    para.push_str(&line);
                }
            }
        }
    }
}

// DD:DQ-75 — Read regexp-delimited blocks safely using BoundedRegex without backtracking DoS.
/// Split `text` into blocks starting on lines matching `start_re` and optionally ending on lines
/// matching `end_re`.
///
/// # Errors
///
/// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
/// corpus limits fail.
pub fn read_regexp_block(
    text: &str,
    start_re: &BoundedRegex,
    end_re: Option<&BoundedRegex>,
) -> Result<Vec<String>> {
    let mut blocks = Vec::new();
    let mut current: Option<String> = None;

    for raw_line in text.split_inclusive('\n') {
        if let Some(ref mut buf) = current {
            if let Some(end_rx) = end_re
                && end_rx.is_match(raw_line)?
            {
                let finished = current.take().unwrap_or_default();
                blocks.push(finished);
                continue;
            }
            if end_re.is_none() && start_re.is_match(raw_line)? {
                let finished = current.replace(raw_line.to_owned()).unwrap_or_default();
                blocks.push(finished);
                continue;
            }
            buf.push_str(raw_line);
        } else if start_re.is_match(raw_line)? {
            current = Some(raw_line.to_owned());
        }
    }

    if let Some(finished) = current {
        blocks.push(finished);
    }
    Ok(blocks)
}

// DD:DQ-75 — Extract top-level parenthesized s-expression blocks in O(n) time.
/// Extract all top-level s-expressions from `text`, optionally stripping comment lines beginning
/// with `comment_char`.
///
/// # Errors
///
/// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
/// corpus limits fail.
pub fn read_sexpr_block(text: &str, comment_char: Option<char>) -> Result<Vec<String>> {
    let cleaned = match comment_char {
        Some(cc) => strip_comment_lines(text, cc),
        None => text.to_owned(),
    };

    let mut tokens = Vec::new();
    let bytes = cleaned.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    while pos < len {
        // Skip whitespace.
        while pos < len
            && cleaned[pos..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        {
            if let Some(ch) = cleaned[pos..].chars().next() {
                pos += ch.len_utf8();
            }
        }
        if pos >= len {
            break;
        }

        let start = pos;
        if bytes[pos] == b'(' {
            let mut depth = 0usize;
            while pos < len {
                let b = bytes[pos];
                if b == b'(' {
                    depth += 1;
                    pos += 1;
                } else if b == b')' {
                    depth = depth.saturating_sub(1);
                    pos += 1;
                    if depth == 0 {
                        break;
                    }
                } else {
                    pos += 1;
                }
            }
            tokens.push(cleaned[start..pos].to_owned());
        } else {
            while pos < len {
                let b = bytes[pos];
                if b == b'(' {
                    break;
                }
                if let Some(ch) = cleaned[pos..].chars().next() {
                    if ch.is_whitespace() {
                        break;
                    }
                    pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(cleaned[start..pos].to_owned());
        }
    }

    Ok(tokens)
}

/// Strip lines beginning immediately with `comment_char` (column 0), preserving newlines.
pub(crate) fn strip_comment_lines(text: &str, comment_char: char) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.starts_with(comment_char) {
            if line.ends_with('\n') {
                out.push('\n');
            }
        } else {
            out.push_str(line);
        }
    }
    out
}

// DD:DQ-75 — Streaming error-propagating block iterator over buffered corpus streams.
/// Streaming iterator yielding parsed items of type `T` one block at a time while propagating errors.
pub struct CorpusBlockIter<R, T, F> {
    reader: R,
    block_fn: F,
    buffer: std::collections::VecDeque<T>,
    done: bool,
    _marker: PhantomData<T>,
}

impl<R, T, F> CorpusBlockIter<R, T, F>
where
    R: BufRead,
    F: FnMut(&mut R) -> Result<Vec<T>>,
{
    /// Create a new [`CorpusBlockIter`] pulling batches from `reader` via `block_fn`.
    pub fn new(reader: R, block_fn: F) -> Self {
        Self {
            reader,
            block_fn,
            buffer: std::collections::VecDeque::new(),
            done: false,
            _marker: PhantomData,
        }
    }
}

impl<R, T, F> Iterator for CorpusBlockIter<R, T, F>
where
    R: BufRead,
    F: FnMut(&mut R) -> Result<Vec<T>>,
{
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(item) = self.buffer.pop_front() {
            return Some(Ok(item));
        }
        if self.done {
            return None;
        }
        match (self.block_fn)(&mut self.reader) {
            Ok(items) => {
                if items.is_empty() {
                    self.done = true;
                    None
                } else {
                    self.buffer.extend(items);
                    self.buffer.pop_front().map(Ok)
                }
            }
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

// DD:DQ-9 — Implement LazySequence for CorpusView so combinators compose deterministically.
// DD:DQ-75 — Provide an immutable Send + Sync snapshot view over corpus items.
/// Immutable, thread-safe corpus view implementing [`LazySequence`] for repeated iteration and
/// composition with `LazySubsequence`, `LazyMap`, `LazyConcatenation`, `LazyZip`, and `LazyEnumerate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusView<T> {
    items: Arc<[T]>,
}

impl<T> CorpusView<T> {
    /// Construct a [`CorpusView`] from a vector of corpus items.
    pub fn from_vec(items: Vec<T>) -> Self {
        Self {
            items: Arc::from(items),
        }
    }

    /// Borrow the underlying slice of items.
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }

    /// Convert this view into an owned `Vec<T>` by cloning elements.
    pub fn to_vec(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.items.to_vec()
    }
}

impl<T> From<Vec<T>> for CorpusView<T> {
    fn from(items: Vec<T>) -> Self {
        Self::from_vec(items)
    }
}

impl<T: Clone + Send + Sync> LazySequence for CorpusView<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        self.items.get(index).cloned()
    }
}

/// Split decoded corpus text into blank-line-separated paragraphs while honoring `limits`.
pub(crate) fn split_blankline_blocks(text: &str, limits: &CorpusLimits) -> Result<Vec<String>> {
    let mut cursor = std::io::Cursor::new(text.as_bytes());
    let mut blocks = Vec::new();
    loop {
        let batch = read_blankline_block_with_limit(&mut cursor, limits.max_line_bytes)?;
        if batch.is_empty() {
            break;
        }
        blocks.extend(batch);
    }
    Ok(blocks)
}
