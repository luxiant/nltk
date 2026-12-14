//! Regular expression chunking (`ChunkString`, `RegexpChunkRule`, `tag_pattern2re_pattern`,
//! `RegexpChunkParser`, `RegexpParser`) built on linear-time [`BoundedRegex`].

use std::fmt;

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::chunk::api::{ChunkNode, ChunkParserI, ChunkTree};
use crate::limits::ParseLimits;

/// Regular-expression character class matching any single tag character (excluding `{`, `}`, `<`, `>`).
pub const CHUNK_TAG_CHAR: &str = r"[^\{\}<>]";

/// Default chunk subtree label used by [`RegexpChunkParser`] (`"NP"`).
pub const DEFAULT_CHUNK_LABEL: &str = "NP";

/// Default root node label used by [`RegexpChunkParser`] and [`RegexpParser`] (`"S"`).
pub const DEFAULT_ROOT_LABEL: &str = "S";

/// Default number of grammar loop passes executed by [`RegexpParser`] (`1`).
pub const DEFAULT_CHUNK_LOOP: usize = 1;

const CHUNK_TAG_PATTERN_SRC: &str = r"\A((([^\{\}<>]|\{\d+,?\}|\{\d*,\d+\})|<[^\{\}<>]+>)*)\z";

fn chunk_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("chunk", msg)
}

// DD:DQ-123 — Convert NLTK chunk tag patterns into linear-time regex patterns with ReDoS bounds.
/// Convert an NLTK tag pattern (such as `"<DT>?<JJ>*<NN.*>+"`) into a regular expression pattern
/// matching `<TAG>` sequences under [`RedosLimits::default`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
/// [`NltkError::Domain`] if input validation, security/resource limits, or processing constraints
/// fail.
pub fn tag_pattern2re_pattern(tag_pattern: &str) -> Result<String> {
    tag_pattern2re_pattern_with_limits(tag_pattern, RedosLimits::default())
}

/// Convert an NLTK tag pattern into a regular expression pattern while enforcing `limits`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
/// [`NltkError::Domain`] if input validation, security/resource limits, or processing constraints
/// fail.
pub fn tag_pattern2re_pattern_with_limits(
    tag_pattern: &str,
    limits: RedosLimits,
) -> Result<String> {
    if tag_pattern.len() > limits.max_pattern_len {
        return Err(NltkError::security_violation(
            SecurityErrorKind::RegexComplexityExceeded,
            format!(
                "tag pattern length {} exceeds max_pattern_len ({})",
                tag_pattern.len(),
                limits.max_pattern_len
            ),
        ));
    }

    // Strip whitespace and expand '<' -> '(<(' and '>' -> ')>)' in one linear pass.
    let mut expanded = String::with_capacity(tag_pattern.len() + 16);
    for ch in tag_pattern.chars() {
        if ch.is_whitespace() {
            continue;
        }
        match ch {
            '<' => expanded.push_str("(<("),
            '>' => expanded.push_str(")>)"),
            other => expanded.push(other),
        }
    }

    // Validate tag pattern syntax without nested quantifiers (CWE-1333).
    let validator = BoundedRegex::new(CHUNK_TAG_PATTERN_SRC, limits)?;
    if !validator.is_match(&expanded)? {
        return Err(chunk_err(format!("bad tag pattern: `{tag_pattern}`")));
    }

    // Replace unescaped `.` with CHUNK_TAG_CHAR in a single linear pass (exact parity with
    // upstream's reversed-string negative lookahead without requiring lookaround).
    let mut out = String::with_capacity(expanded.len() + 32);
    let mut backslashes = 0usize;
    for ch in expanded.chars() {
        if ch == '\\' {
            out.push('\\');
            backslashes += 1;
        } else if ch == '.' {
            if backslashes.is_multiple_of(2) {
                out.push_str(CHUNK_TAG_CHAR);
            } else {
                out.push('.');
            }
            backslashes = 0;
        } else {
            out.push(ch);
            backslashes = 0;
        }
    }

    if out.len() > limits.max_pattern_len {
        return Err(NltkError::security_violation(
            SecurityErrorKind::RegexComplexityExceeded,
            format!(
                "expanded tag pattern length {} exceeds max_pattern_len ({})",
                out.len(),
                limits.max_pattern_len
            ),
        ));
    }

    // Verify the compiled regex is syntactically valid and within size limits.
    let _ = BoundedRegex::new(&out, limits)?;
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkSegment {
    in_chunk: bool,
    text: String,
}

fn split_segments(encoded: &str) -> Result<Vec<ChunkSegment>> {
    let mut segments: Vec<ChunkSegment> = Vec::new();
    let mut in_chunk = false;
    let mut cur = String::new();

    for ch in encoded.chars() {
        match ch {
            '{' => {
                if in_chunk {
                    return Err(chunk_err(format!(
                        "invalid chunkstring: nested `{{` in `{encoded}`"
                    )));
                }
                if !cur.is_empty() {
                    segments.push(ChunkSegment {
                        in_chunk: false,
                        text: std::mem::take(&mut cur),
                    });
                }
                in_chunk = true;
            }
            '}' => {
                if !in_chunk {
                    return Err(chunk_err(format!(
                        "invalid chunkstring: unmatched `}}` in `{encoded}`"
                    )));
                }
                if !cur.is_empty() {
                    segments.push(ChunkSegment {
                        in_chunk: true,
                        text: std::mem::take(&mut cur),
                    });
                }
                in_chunk = false;
            }
            other => cur.push(other),
        }
    }

    if in_chunk {
        return Err(chunk_err(format!(
            "invalid chunkstring: unclosed `{{` in `{encoded}`"
        )));
    }
    if !cur.is_empty() {
        segments.push(ChunkSegment {
            in_chunk: false,
            text: cur,
        });
    }

    Ok(segments)
}

fn render_segments(segments: &[ChunkSegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        if seg.text.is_empty() {
            continue;
        }
        if seg.in_chunk {
            out.push('{');
            out.push_str(&seg.text);
            out.push('}');
        } else {
            out.push_str(&seg.text);
        }
    }
    out
}

fn normalize_segments(raw: Vec<ChunkSegment>) -> Vec<ChunkSegment> {
    let mut out: Vec<ChunkSegment> = Vec::with_capacity(raw.len());
    for seg in raw {
        if seg.text.is_empty() {
            continue;
        }
        if !seg.in_chunk
            && let Some(last) = out.last_mut()
            && !last.in_chunk
        {
            last.text.push_str(&seg.text);
            continue;
        }
        out.push(seg);
    }
    out
}

fn tag_boundaries(text: &str) -> Vec<usize> {
    let mut bounds = Vec::new();
    for (idx, ch) in text.char_indices() {
        if ch == '<' {
            bounds.push(idx);
        }
    }
    bounds.push(text.len());
    bounds
}

fn count_capturing_groups(pattern: &str) -> usize {
    let chars: Vec<char> = pattern.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut in_class = false;
    let mut count = 0usize;

    while i < len {
        let ch = chars[i];
        if ch == '\\' {
            i += 2;
            continue;
        }
        if in_class {
            if ch == ']' {
                in_class = false;
            }
            i += 1;
            continue;
        }
        match ch {
            '[' => {
                in_class = true;
                i += 1;
            }
            '(' => {
                if i + 1 < len && chars[i + 1] == '?' {
                    if (i + 3 < len && chars[i + 2] == 'P' && chars[i + 3] == '<')
                        || (i + 2 < len && chars[i + 2] == '<')
                    {
                        count += 1;
                    }
                } else {
                    count += 1;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }

    count
}

fn piece_tag(node: &ChunkNode) -> &str {
    match node {
        TreeNode::Node(sub) => sub.label().as_str(),
        TreeNode::Leaf((_, pos)) => pos.as_str(),
    }
}

// DD:DQ-123 — Encode shallow chunk structures into brace-delimited `<TAG>` strings without lookaround.
/// String-based encoding of a shallow chunk structure (`{<DT><JJ><NN>}<VBD>`), transformed
/// linearly by [`RegexpChunkRule`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkString {
    root_label: String,
    pieces: Vec<ChunkNode>,
    encoded: String,
    debug_level: u8,
}

impl ChunkString {
    /// Construct a new [`ChunkString`] from a [`ChunkTree`], initially unchunked at the top level.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn new(chunk_struct: &ChunkTree) -> Result<Self> {
        Self::with_debug(chunk_struct, 1)
    }

    /// Construct a new [`ChunkString`] with an explicit validation `debug_level` (`0..=3`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn with_debug(chunk_struct: &ChunkTree, debug_level: u8) -> Result<Self> {
        let pieces = chunk_struct.children().to_vec();
        let mut encoded = String::new();
        for piece in &pieces {
            let tag = piece_tag(piece);
            if tag.is_empty() || tag.chars().any(|c| matches!(c, '{' | '}' | '<' | '>')) {
                return Err(chunk_err(format!(
                    "chunk tag `{tag}` must be non-empty and must not contain `{{`, `}}`, `<`, or `>`"
                )));
            }
            encoded.push('<');
            encoded.push_str(tag);
            encoded.push('>');
        }
        Ok(Self {
            root_label: chunk_struct.label().clone(),
            pieces,
            encoded,
            debug_level,
        })
    }

    /// Borrow the internal `<TAG>` and `{...}` string representation.
    pub fn as_str(&self) -> &str {
        &self.encoded
    }

    /// Borrow the root label recorded from the input [`ChunkTree`].
    pub fn root_label(&self) -> &str {
        &self.root_label
    }

    /// Borrow the underlying pieces encoded by this [`ChunkString`].
    pub fn pieces(&self) -> &[ChunkNode] {
        &self.pieces
    }

    /// Validate that `s` has balanced, non-nested `{...}` braces and (when `verify_tags` is `true`)
    /// preserves the exact tag sequence of `self.pieces`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn verify(&self, s: &str, verify_tags: bool) -> Result<()> {
        let segments = split_segments(s)?;
        let mut tags: Vec<&str> = Vec::with_capacity(self.pieces.len());

        for seg in &segments {
            let bytes = seg.text.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if bytes[i] != b'<' {
                    return Err(chunk_err(format!(
                        "transformation generated invalid chunkstring: `{s}`"
                    )));
                }
                let start = i + 1;
                let Some(rel_end) = seg.text[start..].find('>') else {
                    return Err(chunk_err(format!(
                        "transformation generated invalid chunkstring: unclosed `<` in `{s}`"
                    )));
                };
                let tag = &seg.text[start..start + rel_end];
                if tag.is_empty() || tag.contains('<') {
                    return Err(chunk_err(format!(
                        "transformation generated invalid chunkstring: malformed tag in `{s}`"
                    )));
                }
                tags.push(tag);
                i = start + rel_end + 1;
            }
        }

        if verify_tags {
            if tags.len() != self.pieces.len() {
                return Err(chunk_err(
                    "transformation generated invalid chunkstring: tag count changed",
                ));
            }
            for (got, piece) in tags.iter().zip(self.pieces.iter()) {
                if *got != piece_tag(piece) {
                    return Err(chunk_err(
                        "transformation generated invalid chunkstring: tag changed",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Decode this [`ChunkString`] back into a [`ChunkTree`], labeling each `{...}` chunk with
    /// `chunk_label`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn to_chunkstruct(&self, chunk_label: &str) -> Result<ChunkTree> {
        if self.debug_level > 0 {
            self.verify(&self.encoded, true)?;
        }
        let segments = split_segments(&self.encoded)?;
        let mut out_pieces: Vec<ChunkNode> = Vec::new();
        let mut index = 0usize;

        for seg in segments {
            let count = seg.text.bytes().filter(|&b| b == b'<').count();
            let end = index + count;
            if end > self.pieces.len() {
                return Err(chunk_err(
                    "chunkstring tag count exceeds original piece count",
                ));
            }
            let slice = &self.pieces[index..end];
            if seg.in_chunk {
                out_pieces.push(TreeNode::Node(Tree::new(
                    chunk_label.to_owned(),
                    slice.to_vec(),
                )));
            } else {
                out_pieces.extend(slice.iter().cloned());
            }
            index = end;
        }

        if index != self.pieces.len() {
            return Err(chunk_err(
                "chunkstring tag count does not match original piece count",
            ));
        }

        Ok(Tree::new(self.root_label.clone(), out_pieces))
    }

    /// Apply a raw regular expression transformation using [`BoundedRegex`] and validate the result.
    ///
    /// Supports `$0`, `$N`, `${N}`, `\N`, `\g<N>` capture references, plus `$$` and `\\` escapes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn xform(&mut self, regexp: &BoundedRegex, repl: &str) -> Result<()> {
        let matches = regexp.find_all(&self.encoded)?;
        let mut rebuilt = String::with_capacity(self.encoded.len() + 16);
        let mut last = 0usize;

        for (start, end) in matches {
            rebuilt.push_str(&self.encoded[last..start]);
            let matched = &self.encoded[start..end];
            let expanded = expand_replacement(regexp, matched, repl)?;
            rebuilt.push_str(&expanded);
            last = end;
        }
        rebuilt.push_str(&self.encoded[last..]);

        self.commit_encoded(rebuilt)
    }

    fn commit_encoded(&mut self, raw: String) -> Result<()> {
        let cleaned = raw.replace("{}", "");
        if self.debug_level > 1 {
            self.verify(&cleaned, self.debug_level > 2)?;
        }
        self.encoded = cleaned;
        Ok(())
    }

    /// Format the chunkstring with alignment spaces matching upstream `ChunkString.__str__`.
    pub fn format_aligned(&self) -> String {
        if self.encoded.is_empty() {
            return String::new();
        }
        let chars: Vec<char> = self.encoded.chars().collect();
        let mut out = String::with_capacity(self.encoded.len() + 16);
        for (i, &ch) in chars.iter().enumerate() {
            if ch == '<' {
                if i == 0 || (chars[i - 1] != '{' && !out.ends_with(' ')) {
                    out.push(' ');
                }
                out.push('<');
            } else if ch == '>' {
                out.push('>');
                let next_is_close_brace = i + 1 < chars.len() && chars[i + 1] == '}';
                if !next_is_close_brace {
                    out.push(' ');
                }
            } else {
                out.push(ch);
            }
        }
        out
    }
}

impl fmt::Display for ChunkString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_aligned())
    }
}

fn expand_replacement(regexp: &BoundedRegex, matched: &str, repl: &str) -> Result<String> {
    let chars: Vec<char> = repl.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(repl.len() + matched.len());
    let mut i = 0usize;

    while i < len {
        match chars[i] {
            '$' if i + 1 < len => {
                if chars[i + 1] == '$' {
                    out.push('$');
                    i += 2;
                } else if chars[i + 1] == '{' {
                    if let Some((group_idx, next_i)) = parse_braced_group(&chars, i + 2) {
                        append_group(regexp, matched, group_idx, &mut out)?;
                        i = next_i;
                    } else {
                        out.push('$');
                        i += 1;
                    }
                } else if chars[i + 1].is_ascii_digit() {
                    let (group_idx, next_i) = parse_digits(&chars, i + 1);
                    append_group(regexp, matched, group_idx, &mut out)?;
                    i = next_i;
                } else {
                    out.push('$');
                    i += 1;
                }
            }
            '\\' if i + 1 < len => {
                if chars[i + 1] == '\\' {
                    out.push('\\');
                    i += 2;
                } else if chars[i + 1] == 'g' && i + 2 < len && chars[i + 2] == '<' {
                    if let Some((group_idx, next_i)) = parse_angled_group(&chars, i + 3) {
                        append_group(regexp, matched, group_idx, &mut out)?;
                        i = next_i;
                    } else {
                        out.push('\\');
                        i += 1;
                    }
                } else if chars[i + 1].is_ascii_digit() {
                    let (group_idx, next_i) = parse_digits(&chars, i + 1);
                    append_group(regexp, matched, group_idx, &mut out)?;
                    i = next_i;
                } else {
                    out.push(chars[i + 1]);
                    i += 2;
                }
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }

    Ok(out)
}

fn parse_digits(chars: &[char], start: usize) -> (usize, usize) {
    let mut i = start;
    let mut val = 0usize;
    while i < chars.len() && chars[i].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add((chars[i] as u8 - b'0') as usize);
        i += 1;
    }
    (val, i)
}

fn parse_braced_group(chars: &[char], start: usize) -> Option<(usize, usize)> {
    if start >= chars.len() || !chars[start].is_ascii_digit() {
        return None;
    }
    let (val, end) = parse_digits(chars, start);
    if end < chars.len() && chars[end] == '}' {
        Some((val, end + 1))
    } else {
        None
    }
}

fn parse_angled_group(chars: &[char], start: usize) -> Option<(usize, usize)> {
    if start >= chars.len() || !chars[start].is_ascii_digit() {
        return None;
    }
    let (val, end) = parse_digits(chars, start);
    if end < chars.len() && chars[end] == '>' {
        Some((val, end + 1))
    } else {
        None
    }
}

fn append_group(
    regexp: &BoundedRegex,
    matched: &str,
    group_idx: usize,
    out: &mut String,
) -> Result<()> {
    if group_idx == 0 {
        out.push_str(matched);
    } else if let Some(cap) = regexp.capture_group(matched, group_idx)? {
        out.push_str(cap);
    }
    Ok(())
}

// DD:DQ-16 — Mark extensible RegexpChunkRule enum #[non_exhaustive].
// DD:DQ-123 — Provide all 8 structured NLTK chunk rules plus Custom, executed via linear segment scanning.
/// Transformation rule applied to a [`ChunkString`] by [`RegexpChunkParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegexpChunkRule {
    /// Chunk any strip substring matching `tag_pattern` (`{pattern}`).
    Chunk {
        /// NLTK tag pattern to chunk.
        tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Strip (chink) any in-chunk substring matching `tag_pattern` (`}pattern{`).
    Strip {
        /// NLTK tag pattern to remove from chunks.
        tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Unchunk any complete chunk whose entire contents match `tag_pattern`.
    UnChunk {
        /// NLTK tag pattern matching an entire chunk.
        tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Merge adjacent chunks when the left ends with `left_tag_pattern` and the right starts with
    /// `right_tag_pattern` (`left{}right`).
    Merge {
        /// Tag pattern matching the end of the left chunk.
        left_tag_pattern: String,
        /// Tag pattern matching the start of the right chunk.
        right_tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Split a chunk between a match of `left_tag_pattern` and a following match of
    /// `right_tag_pattern` (`left}{right`).
    Split {
        /// Tag pattern matching the left side of the split boundary.
        left_tag_pattern: String,
        /// Tag pattern matching the right side of the split boundary.
        right_tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Expand a chunk left into an immediately preceding strip (`left{right` expansion).
    ExpandLeft {
        /// Tag pattern matching the end of the preceding strip.
        left_tag_pattern: String,
        /// Tag pattern matching the start of the chunk.
        right_tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Expand a chunk right into an immediately following strip (`left}right` expansion).
    ExpandRight {
        /// Tag pattern matching the end of the chunk.
        left_tag_pattern: String,
        /// Tag pattern matching the start of the following strip.
        right_tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// Chunk a strip substring matching `chunk_tag_pattern` surrounded by left/right context
    /// patterns (`left{chunk}right`).
    ChunkWithContext {
        /// Tag pattern matching the left strip context.
        left_context_tag_pattern: String,
        /// Tag pattern matching the chunked core.
        chunk_tag_pattern: String,
        /// Tag pattern matching the right strip context.
        right_context_tag_pattern: String,
        /// Short rule description.
        descr: String,
    },
    /// General regex substitution rule applied directly to the encoded [`ChunkString`].
    Custom {
        /// Raw regular expression pattern (without lookaround).
        pattern: String,
        /// Replacement template (`$0`, `$1`, `\g<1>`, etc.).
        replacement: String,
        /// Short rule description.
        descr: String,
    },
}

impl RegexpChunkRule {
    /// Construct a validated [`RegexpChunkRule::Chunk`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn chunk(tag_pattern: impl Into<String>, descr: impl Into<String>) -> Result<Self> {
        let tag_pattern = tag_pattern.into();
        let _ = tag_pattern2re_pattern(&tag_pattern)?;
        Ok(Self::Chunk {
            tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::Strip`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn strip(tag_pattern: impl Into<String>, descr: impl Into<String>) -> Result<Self> {
        let tag_pattern = tag_pattern.into();
        let _ = tag_pattern2re_pattern(&tag_pattern)?;
        Ok(Self::Strip {
            tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::UnChunk`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn unchunk(tag_pattern: impl Into<String>, descr: impl Into<String>) -> Result<Self> {
        let tag_pattern = tag_pattern.into();
        let _ = tag_pattern2re_pattern(&tag_pattern)?;
        Ok(Self::UnChunk {
            tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::Merge`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn merge(
        left_tag_pattern: impl Into<String>,
        right_tag_pattern: impl Into<String>,
        descr: impl Into<String>,
    ) -> Result<Self> {
        let left_tag_pattern = left_tag_pattern.into();
        let right_tag_pattern = right_tag_pattern.into();
        let _ = tag_pattern2re_pattern(&left_tag_pattern)?;
        let _ = tag_pattern2re_pattern(&right_tag_pattern)?;
        Ok(Self::Merge {
            left_tag_pattern,
            right_tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::Split`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn split(
        left_tag_pattern: impl Into<String>,
        right_tag_pattern: impl Into<String>,
        descr: impl Into<String>,
    ) -> Result<Self> {
        let left_tag_pattern = left_tag_pattern.into();
        let right_tag_pattern = right_tag_pattern.into();
        let _ = tag_pattern2re_pattern(&left_tag_pattern)?;
        let _ = tag_pattern2re_pattern(&right_tag_pattern)?;
        Ok(Self::Split {
            left_tag_pattern,
            right_tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::ExpandLeft`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn expand_left(
        left_tag_pattern: impl Into<String>,
        right_tag_pattern: impl Into<String>,
        descr: impl Into<String>,
    ) -> Result<Self> {
        let left_tag_pattern = left_tag_pattern.into();
        let right_tag_pattern = right_tag_pattern.into();
        let _ = tag_pattern2re_pattern(&left_tag_pattern)?;
        let _ = tag_pattern2re_pattern(&right_tag_pattern)?;
        Ok(Self::ExpandLeft {
            left_tag_pattern,
            right_tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::ExpandRight`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn expand_right(
        left_tag_pattern: impl Into<String>,
        right_tag_pattern: impl Into<String>,
        descr: impl Into<String>,
    ) -> Result<Self> {
        let left_tag_pattern = left_tag_pattern.into();
        let right_tag_pattern = right_tag_pattern.into();
        let _ = tag_pattern2re_pattern(&left_tag_pattern)?;
        let _ = tag_pattern2re_pattern(&right_tag_pattern)?;
        Ok(Self::ExpandRight {
            left_tag_pattern,
            right_tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::ChunkWithContext`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn chunk_with_context(
        left_context_tag_pattern: impl Into<String>,
        chunk_tag_pattern: impl Into<String>,
        right_context_tag_pattern: impl Into<String>,
        descr: impl Into<String>,
    ) -> Result<Self> {
        let left_context_tag_pattern = left_context_tag_pattern.into();
        let chunk_tag_pattern = chunk_tag_pattern.into();
        let right_context_tag_pattern = right_context_tag_pattern.into();
        let _ = tag_pattern2re_pattern(&left_context_tag_pattern)?;
        let _ = tag_pattern2re_pattern(&chunk_tag_pattern)?;
        let _ = tag_pattern2re_pattern(&right_context_tag_pattern)?;
        Ok(Self::ChunkWithContext {
            left_context_tag_pattern,
            chunk_tag_pattern,
            right_context_tag_pattern,
            descr: descr.into(),
        })
    }

    /// Construct a validated [`RegexpChunkRule::Custom`] rule.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn custom(
        pattern: impl Into<String>,
        replacement: impl Into<String>,
        descr: impl Into<String>,
    ) -> Result<Self> {
        let pattern = pattern.into();
        let _ = BoundedRegex::new(&pattern, RedosLimits::default())?;
        Ok(Self::Custom {
            pattern,
            replacement: replacement.into(),
            descr: descr.into(),
        })
    }

    /// Parse a chunk rule string (`{pat}`, `}pat{`, `l}{r`, `l{}r`, `l{c}r`, with optional `# comment`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn from_string(s: &str) -> Result<Self> {
        Self::from_string_with_limits(s, RedosLimits::default())
    }

    /// Parse a chunk rule string while enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn from_string_with_limits(s: &str, limits: RedosLimits) -> Result<Self> {
        let (rule_raw, comment) = split_unescaped_comment(s);
        let rule = rule_raw.trim();
        let descr = comment.trim().to_owned();

        if rule.is_empty() {
            return Err(chunk_err("empty chunk pattern"));
        }

        if rule.starts_with('{') && rule.ends_with('}') && rule.len() >= 2 {
            let inner = &rule[1..rule.len() - 1];
            let _ = tag_pattern2re_pattern_with_limits(inner, limits)?;
            return Ok(Self::Chunk {
                tag_pattern: inner.to_owned(),
                descr,
            });
        }
        if rule.starts_with('}') && rule.ends_with('{') && rule.len() >= 2 {
            let inner = &rule[1..rule.len() - 1];
            let _ = tag_pattern2re_pattern_with_limits(inner, limits)?;
            return Ok(Self::Strip {
                tag_pattern: inner.to_owned(),
                descr,
            });
        }
        if let Some((left, right)) = rule.split_once("}{") {
            if right.contains("}{") {
                return Err(chunk_err(format!("illegal chunk pattern: `{rule}`")));
            }
            let _ = tag_pattern2re_pattern_with_limits(left, limits)?;
            let _ = tag_pattern2re_pattern_with_limits(right, limits)?;
            return Ok(Self::Split {
                left_tag_pattern: left.to_owned(),
                right_tag_pattern: right.to_owned(),
                descr,
            });
        }
        if let Some((left, right)) = rule.split_once("{}") {
            if right.contains("{}") {
                return Err(chunk_err(format!("illegal chunk pattern: `{rule}`")));
            }
            let _ = tag_pattern2re_pattern_with_limits(left, limits)?;
            let _ = tag_pattern2re_pattern_with_limits(right, limits)?;
            return Ok(Self::Merge {
                left_tag_pattern: left.to_owned(),
                right_tag_pattern: right.to_owned(),
                descr,
            });
        }

        // Context rule: left{chunk}right where left, chunk, right contain no `{` or `}`.
        if let Some((left, rest)) = rule.split_once('{')
            && let Some((chunk, right)) = rest.split_once('}')
            && !left.contains('}')
            && !chunk.contains('{')
            && !right.contains('{')
            && !right.contains('}')
        {
            let _ = tag_pattern2re_pattern_with_limits(left, limits)?;
            let _ = tag_pattern2re_pattern_with_limits(chunk, limits)?;
            let _ = tag_pattern2re_pattern_with_limits(right, limits)?;
            return Ok(Self::ChunkWithContext {
                left_context_tag_pattern: left.to_owned(),
                chunk_tag_pattern: chunk.to_owned(),
                right_context_tag_pattern: right.to_owned(),
                descr,
            });
        }

        Err(chunk_err(format!("illegal chunk pattern: `{rule}`")))
    }

    /// Borrow the short description string associated with this rule.
    pub fn descr(&self) -> &str {
        match self {
            Self::Chunk { descr, .. }
            | Self::Strip { descr, .. }
            | Self::UnChunk { descr, .. }
            | Self::Merge { descr, .. }
            | Self::Split { descr, .. }
            | Self::ExpandLeft { descr, .. }
            | Self::ExpandRight { descr, .. }
            | Self::ChunkWithContext { descr, .. }
            | Self::Custom { descr, .. } => descr.as_str(),
        }
    }

    /// Apply this rule to `chunkstr` using [`RedosLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn apply(&self, chunkstr: &mut ChunkString) -> Result<()> {
        self.apply_with_limits(chunkstr, RedosLimits::default())
    }

    /// Apply this rule to `chunkstr` while enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn apply_with_limits(&self, chunkstr: &mut ChunkString, limits: RedosLimits) -> Result<()> {
        let compiled = CompiledRule::compile(self, limits)?;
        compiled.apply(chunkstr)
    }
}

impl fmt::Display for RegexpChunkRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chunk { tag_pattern, .. } => write!(f, "<ChunkRule: '{tag_pattern}'>"),
            Self::Strip { tag_pattern, .. } => write!(f, "<StripRule: '{tag_pattern}'>"),
            Self::UnChunk { tag_pattern, .. } => write!(f, "<UnChunkRule: '{tag_pattern}'>"),
            Self::Merge {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => write!(
                f,
                "<MergeRule: '{left_tag_pattern}', '{right_tag_pattern}'>"
            ),
            Self::Split {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => write!(
                f,
                "<SplitRule: '{left_tag_pattern}', '{right_tag_pattern}'>"
            ),
            Self::ExpandLeft {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => write!(
                f,
                "<ExpandLeftRule: '{left_tag_pattern}', '{right_tag_pattern}'>"
            ),
            Self::ExpandRight {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => write!(
                f,
                "<ExpandRightRule: '{left_tag_pattern}', '{right_tag_pattern}'>"
            ),
            Self::ChunkWithContext {
                left_context_tag_pattern,
                chunk_tag_pattern,
                right_context_tag_pattern,
                ..
            } => write!(
                f,
                "<ChunkRuleWithContext: '{left_context_tag_pattern}', '{chunk_tag_pattern}', '{right_context_tag_pattern}'>"
            ),
            Self::Custom {
                pattern,
                replacement,
                ..
            } => write!(f, "<RegexpChunkRule: '{pattern}'->'{replacement}'>"),
        }
    }
}

fn split_unescaped_comment(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'#' {
            return (&s[..i], &s[i + 1..]);
        }
        i += 1;
    }
    (s, "")
}

#[derive(Debug, Clone)]
enum CompiledRule {
    Chunk {
        pat: BoundedRegex,
    },
    Strip {
        pat: BoundedRegex,
    },
    UnChunk {
        full_pat: BoundedRegex,
    },
    Merge {
        left_end: BoundedRegex,
        right_start: BoundedRegex,
    },
    Split {
        left_exact: BoundedRegex,
        right_start: BoundedRegex,
    },
    ExpandLeft {
        left_end: BoundedRegex,
        right_start: BoundedRegex,
    },
    ExpandRight {
        left_end: BoundedRegex,
        right_start: BoundedRegex,
    },
    ChunkWithContext {
        combined: BoundedRegex,
        left_group: usize,
        chunk_group: usize,
        right_group: usize,
    },
    Custom {
        rx: BoundedRegex,
        replacement: String,
    },
}

impl CompiledRule {
    fn compile(rule: &RegexpChunkRule, limits: RedosLimits) -> Result<Self> {
        match rule {
            RegexpChunkRule::Chunk { tag_pattern, .. } => {
                let re_pat = tag_pattern2re_pattern_with_limits(tag_pattern, limits)?;
                Ok(Self::Chunk {
                    pat: BoundedRegex::new(&re_pat, limits)?,
                })
            }
            RegexpChunkRule::Strip { tag_pattern, .. } => {
                let re_pat = tag_pattern2re_pattern_with_limits(tag_pattern, limits)?;
                Ok(Self::Strip {
                    pat: BoundedRegex::new(&re_pat, limits)?,
                })
            }
            RegexpChunkRule::UnChunk { tag_pattern, .. } => {
                let re_pat = tag_pattern2re_pattern_with_limits(tag_pattern, limits)?;
                let anchored = format!(r"\A(?:{re_pat})\z");
                Ok(Self::UnChunk {
                    full_pat: BoundedRegex::new(&anchored, limits)?,
                })
            }
            RegexpChunkRule::Merge {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => {
                let l_re = tag_pattern2re_pattern_with_limits(left_tag_pattern, limits)?;
                let r_re = tag_pattern2re_pattern_with_limits(right_tag_pattern, limits)?;
                Ok(Self::Merge {
                    left_end: BoundedRegex::new(&format!(r"(?:{l_re})\z"), limits)?,
                    right_start: BoundedRegex::new(&format!(r"\A(?:{r_re})"), limits)?,
                })
            }
            RegexpChunkRule::Split {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => {
                let l_re = tag_pattern2re_pattern_with_limits(left_tag_pattern, limits)?;
                let r_re = tag_pattern2re_pattern_with_limits(right_tag_pattern, limits)?;
                Ok(Self::Split {
                    left_exact: BoundedRegex::new(&format!(r"\A(?:{l_re})\z"), limits)?,
                    right_start: BoundedRegex::new(&format!(r"\A(?:{r_re})"), limits)?,
                })
            }
            RegexpChunkRule::ExpandLeft {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => {
                let l_re = tag_pattern2re_pattern_with_limits(left_tag_pattern, limits)?;
                let r_re = tag_pattern2re_pattern_with_limits(right_tag_pattern, limits)?;
                Ok(Self::ExpandLeft {
                    left_end: BoundedRegex::new(&format!(r"(?:{l_re})\z"), limits)?,
                    right_start: BoundedRegex::new(&format!(r"\A(?:{r_re})"), limits)?,
                })
            }
            RegexpChunkRule::ExpandRight {
                left_tag_pattern,
                right_tag_pattern,
                ..
            } => {
                let l_re = tag_pattern2re_pattern_with_limits(left_tag_pattern, limits)?;
                let r_re = tag_pattern2re_pattern_with_limits(right_tag_pattern, limits)?;
                Ok(Self::ExpandRight {
                    left_end: BoundedRegex::new(&format!(r"(?:{l_re})\z"), limits)?,
                    right_start: BoundedRegex::new(&format!(r"\A(?:{r_re})"), limits)?,
                })
            }
            RegexpChunkRule::ChunkWithContext {
                left_context_tag_pattern,
                chunk_tag_pattern,
                right_context_tag_pattern,
                ..
            } => {
                let l_re = tag_pattern2re_pattern_with_limits(left_context_tag_pattern, limits)?;
                let c_re = tag_pattern2re_pattern_with_limits(chunk_tag_pattern, limits)?;
                let r_re = tag_pattern2re_pattern_with_limits(right_context_tag_pattern, limits)?;
                let left_group = 1usize;
                let chunk_group = left_group + 1 + count_capturing_groups(&l_re);
                let right_group = chunk_group + 1 + count_capturing_groups(&c_re);
                let combined_src = format!("({l_re})({c_re})({r_re})");
                Ok(Self::ChunkWithContext {
                    combined: BoundedRegex::new(&combined_src, limits)?,
                    left_group,
                    chunk_group,
                    right_group,
                })
            }
            RegexpChunkRule::Custom {
                pattern,
                replacement,
                ..
            } => Ok(Self::Custom {
                rx: BoundedRegex::new(pattern, limits)?,
                replacement: replacement.clone(),
            }),
        }
    }

    fn apply(&self, chunkstr: &mut ChunkString) -> Result<()> {
        if let Self::Custom { rx, replacement } = self {
            return chunkstr.xform(rx, replacement);
        }

        let segments = split_segments(chunkstr.as_str())?;
        let mut out: Vec<ChunkSegment> = Vec::with_capacity(segments.len() + 4);

        match self {
            Self::Chunk { pat } => {
                for seg in segments {
                    if seg.in_chunk {
                        out.push(seg);
                        continue;
                    }
                    let matches = pat.find_all(&seg.text)?;
                    let mut last = 0usize;
                    for (start, end) in matches {
                        if start > last {
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: seg.text[last..start].to_owned(),
                            });
                        }
                        if end > start {
                            out.push(ChunkSegment {
                                in_chunk: true,
                                text: seg.text[start..end].to_owned(),
                            });
                        }
                        last = end;
                    }
                    if last < seg.text.len() {
                        out.push(ChunkSegment {
                            in_chunk: false,
                            text: seg.text[last..].to_owned(),
                        });
                    }
                }
            }
            Self::Strip { pat } => {
                for seg in segments {
                    if !seg.in_chunk {
                        out.push(seg);
                        continue;
                    }
                    let matches = pat.find_all(&seg.text)?;
                    let mut last = 0usize;
                    for (start, end) in matches {
                        if start > last {
                            out.push(ChunkSegment {
                                in_chunk: true,
                                text: seg.text[last..start].to_owned(),
                            });
                        }
                        if end > start {
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: seg.text[start..end].to_owned(),
                            });
                        }
                        last = end;
                    }
                    if last < seg.text.len() {
                        out.push(ChunkSegment {
                            in_chunk: true,
                            text: seg.text[last..].to_owned(),
                        });
                    }
                }
            }
            Self::UnChunk { full_pat } => {
                for seg in segments {
                    if seg.in_chunk && full_pat.is_match(&seg.text)? {
                        out.push(ChunkSegment {
                            in_chunk: false,
                            text: seg.text,
                        });
                    } else {
                        out.push(seg);
                    }
                }
            }
            Self::Merge {
                left_end,
                right_start,
            } => {
                let mut merge_with_next = vec![false; segments.len()];
                for i in 0..segments.len().saturating_sub(1) {
                    if segments[i].in_chunk
                        && segments[i + 1].in_chunk
                        && left_end.is_match(&segments[i].text)?
                        && right_start.is_match(&segments[i + 1].text)?
                    {
                        merge_with_next[i] = true;
                    }
                }
                let mut i = 0usize;
                while i < segments.len() {
                    let mut cur = segments[i].clone();
                    while i < merge_with_next.len() && merge_with_next[i] {
                        i += 1;
                        cur.text.push_str(&segments[i].text);
                    }
                    out.push(cur);
                    i += 1;
                }
            }
            Self::Split {
                left_exact,
                right_start,
            } => {
                for seg in segments {
                    if !seg.in_chunk {
                        out.push(seg);
                        continue;
                    }
                    let split_points = compute_split_points(&seg.text, left_exact, right_start)?;
                    if split_points.is_empty() {
                        out.push(seg);
                    } else {
                        let mut prev = 0usize;
                        for pt in split_points {
                            if pt > prev {
                                out.push(ChunkSegment {
                                    in_chunk: true,
                                    text: seg.text[prev..pt].to_owned(),
                                });
                            }
                            prev = pt;
                        }
                        if prev < seg.text.len() {
                            out.push(ChunkSegment {
                                in_chunk: true,
                                text: seg.text[prev..].to_owned(),
                            });
                        }
                    }
                }
            }
            Self::ExpandLeft {
                left_end,
                right_start,
            } => {
                let mut work = segments;
                for i in 0..work.len().saturating_sub(1) {
                    if !work[i].in_chunk
                        && work[i + 1].in_chunk
                        && right_start.is_match(&work[i + 1].text)?
                        && let Some((m_start, m_end)) = left_end.find(&work[i].text)?
                        && m_end == work[i].text.len()
                        && m_start < m_end
                    {
                        let moved = work[i].text.split_off(m_start);
                        work[i + 1].text.insert_str(0, &moved);
                    }
                }
                out = work;
            }
            Self::ExpandRight {
                left_end,
                right_start,
            } => {
                let mut work = segments;
                for i in 0..work.len().saturating_sub(1) {
                    if work[i].in_chunk
                        && !work[i + 1].in_chunk
                        && left_end.is_match(&work[i].text)?
                        && let Some((m_start, m_end)) = right_start.find(&work[i + 1].text)?
                        && m_start == 0
                        && m_end > 0
                    {
                        let tail = work[i + 1].text.split_off(m_end);
                        let moved = std::mem::replace(&mut work[i + 1].text, tail);
                        work[i].text.push_str(&moved);
                    }
                }
                out = work;
            }
            Self::ChunkWithContext {
                combined,
                left_group,
                chunk_group,
                right_group,
            } => {
                for seg in segments {
                    if seg.in_chunk {
                        out.push(seg);
                        continue;
                    }
                    let mut cursor = 0usize;
                    let text = seg.text.as_str();
                    while cursor < text.len() {
                        let sub = &text[cursor..];
                        let Some((m_start, m_end)) = combined.find(sub)? else {
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: sub.to_owned(),
                            });
                            break;
                        };
                        if m_start > 0 {
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: sub[..m_start].to_owned(),
                            });
                        }
                        let matched = &sub[m_start..m_end];
                        let left_str = combined.capture_group(matched, *left_group)?.unwrap_or("");
                        let chunk_str =
                            combined.capture_group(matched, *chunk_group)?.unwrap_or("");
                        let right_str =
                            combined.capture_group(matched, *right_group)?.unwrap_or("");

                        if !left_str.is_empty() {
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: left_str.to_owned(),
                            });
                        }
                        if !chunk_str.is_empty() {
                            out.push(ChunkSegment {
                                in_chunk: true,
                                text: chunk_str.to_owned(),
                            });
                        }
                        if !right_str.is_empty() {
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: right_str.to_owned(),
                            });
                        }
                        if m_end == 0 {
                            let step = sub.chars().next().map_or(1, char::len_utf8);
                            out.push(ChunkSegment {
                                in_chunk: false,
                                text: sub[..step].to_owned(),
                            });
                            cursor += step;
                        } else {
                            cursor += m_end;
                        }
                    }
                }
            }
            Self::Custom { .. } => {}
        }

        let normalized = normalize_segments(out);
        let rendered = render_segments(&normalized);
        chunkstr.commit_encoded(rendered)
    }
}

fn compute_split_points(
    text: &str,
    left_exact: &BoundedRegex,
    right_start: &BoundedRegex,
) -> Result<Vec<usize>> {
    let bounds = tag_boundaries(text);
    let n = bounds.len();
    let mut can_right = vec![false; n];
    for (idx, &b) in bounds.iter().enumerate() {
        can_right[idx] = right_start.is_match(&text[b..])?;
    }

    let mut splits = Vec::new();
    let mut start_idx = 0usize;
    while start_idx < n {
        let mut found_mid: Option<usize> = None;
        // Greedy longest match for LEFT at start_idx whose end satisfies RIGHT.
        for mid_idx in (start_idx..n).rev() {
            if !can_right[mid_idx] {
                continue;
            }
            let slice = &text[bounds[start_idx]..bounds[mid_idx]];
            if left_exact.is_match(slice)? {
                found_mid = Some(mid_idx);
                break;
            }
        }

        if let Some(mid_idx) = found_mid {
            let split_byte = bounds[mid_idx];
            if split_byte > 0 && split_byte < text.len() {
                splits.push(split_byte);
            }
            if mid_idx > start_idx {
                start_idx = mid_idx;
            } else {
                start_idx += 1;
            }
        } else {
            start_idx += 1;
        }
    }

    Ok(splits)
}

// DD:DQ-123 — Single-stage regular expression chunk parser applying ordered RegexpChunkRules.
/// Regular-expression chunk parser that applies a sequence of [`RegexpChunkRule`]s to identify
/// chunks of a single label (default `"NP"`).
#[derive(Debug, Clone)]
pub struct RegexpChunkParser {
    rules: Vec<RegexpChunkRule>,
    compiled: Vec<CompiledRule>,
    chunk_label: String,
    root_label: String,
    limits: ParseLimits,
    redos_limits: RedosLimits,
}

impl RegexpChunkParser {
    /// Construct a new [`RegexpChunkParser`] with default labels (`chunk_label = "NP"`,
    /// `root_label = "S"`) and default resource limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn new(rules: Vec<RegexpChunkRule>) -> Result<Self> {
        Self::with_options(
            rules,
            DEFAULT_CHUNK_LABEL,
            DEFAULT_ROOT_LABEL,
            ParseLimits::default(),
            RedosLimits::default(),
        )
    }

    /// Construct a [`RegexpChunkParser`] with explicit `chunk_label`, `root_label`,
    /// [`ParseLimits`], and [`RedosLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn with_options(
        rules: Vec<RegexpChunkRule>,
        chunk_label: impl Into<String>,
        root_label: impl Into<String>,
        limits: ParseLimits,
        redos_limits: RedosLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let mut compiled = Vec::with_capacity(rules.len());
        for rule in &rules {
            compiled.push(CompiledRule::compile(rule, redos_limits)?);
        }
        Ok(Self {
            rules,
            compiled,
            chunk_label: chunk_label.into(),
            root_label: root_label.into(),
            limits,
            redos_limits,
        })
    }

    /// Borrow the ordered slice of [`RegexpChunkRule`]s.
    pub fn rules(&self) -> &[RegexpChunkRule] {
        &self.rules
    }

    /// Borrow the chunk subtree label assigned by this parser.
    pub fn chunk_label(&self) -> &str {
        &self.chunk_label
    }

    /// Borrow the root tree label assigned by this parser.
    pub fn root_label(&self) -> &str {
        &self.root_label
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Borrow the active [`RedosLimits`].
    pub fn redos_limits(&self) -> &RedosLimits {
        &self.redos_limits
    }
}

impl ChunkParserI for RegexpChunkParser {
    fn parse(&self, tokens: &[(String, String)]) -> Result<ChunkTree> {
        self.limits.check_token_count(tokens.len())?;
        if tokens.is_empty() {
            return Ok(Tree::new(self.root_label.clone(), Vec::new()));
        }
        let initial = Tree::new(
            self.root_label.clone(),
            tokens.iter().cloned().map(TreeNode::Leaf).collect(),
        );
        self.parse_tree(&initial)
    }

    fn parse_tree(&self, tree: &ChunkTree) -> Result<ChunkTree> {
        let leaf_count = tree.leaves().len();
        self.limits.check_token_count(leaf_count)?;
        if tree.children().is_empty() {
            return Ok(Tree::new(tree.label().clone(), Vec::new()));
        }
        let mut chunkstr = ChunkString::new(tree)?;
        for compiled_rule in &self.compiled {
            compiled_rule.apply(&mut chunkstr)?;
        }
        chunkstr.to_chunkstruct(&self.chunk_label)
    }
}

impl fmt::Display for RegexpChunkParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "RegexpChunkParser with {} rules:", self.rules.len())?;
        let margin = self
            .rules
            .iter()
            .map(|r| r.descr().len())
            .max()
            .unwrap_or(0);
        for (idx, rule) in self.rules.iter().enumerate() {
            if margin < 35 {
                write!(
                    f,
                    "    {:<width$}{}",
                    rule.descr(),
                    rule,
                    width = margin + 3
                )?;
            } else {
                write!(f, "    {}\n      {}", rule.descr(), rule)?;
            }
            if idx + 1 < self.rules.len() {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

// DD:DQ-122 — Enforce ParseLimits::max_chunk_loops and max_tokens on RegexpParser.
// DD:DQ-123 — Multi-stage cascading grammar-based RegexpParser with BoundedRegex.
/// Grammar-based cascading regular-expression chunk parser (`NP: {<DT>?<JJ>*<NN>}`).
#[derive(Debug, Clone)]
pub struct RegexpParser {
    stages: Vec<RegexpChunkParser>,
    root_label: String,
    loop_count: usize,
    limits: ParseLimits,
    redos_limits: RedosLimits,
}

impl RegexpParser {
    /// Parse a multi-stage chunk grammar string using default `root_label = "S"`, `loop = 1`,
    /// and default resource limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn new(grammar: &str) -> Result<Self> {
        Self::with_options(
            grammar,
            DEFAULT_ROOT_LABEL,
            DEFAULT_CHUNK_LOOP,
            ParseLimits::default(),
            RedosLimits::default(),
        )
    }

    /// Parse a chunk grammar string with explicit `root_label`, `loop_count`, [`ParseLimits`],
    /// and [`RedosLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn with_options(
        grammar: &str,
        root_label: impl Into<String>,
        loop_count: usize,
        limits: ParseLimits,
        redos_limits: RedosLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if loop_count > limits.max_chunk_loops {
            return Err(NltkError::invalid_argument(
                "loop",
                format!(
                    "chunk loop count ({loop_count}) exceeds max_chunk_loops ({})",
                    limits.max_chunk_loops
                ),
            ));
        }
        let root_label = root_label.into();
        let stages = parse_chunk_grammar(grammar, &root_label, limits, redos_limits)?;
        Ok(Self {
            stages,
            root_label,
            loop_count,
            limits,
            redos_limits,
        })
    }

    /// Construct a [`RegexpParser`] directly from pre-built [`RegexpChunkParser`] stages.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_stages(
        stages: Vec<RegexpChunkParser>,
        root_label: impl Into<String>,
        loop_count: usize,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if loop_count > limits.max_chunk_loops {
            return Err(NltkError::invalid_argument(
                "loop",
                format!(
                    "chunk loop count ({loop_count}) exceeds max_chunk_loops ({})",
                    limits.max_chunk_loops
                ),
            ));
        }
        Ok(Self {
            stages,
            root_label: root_label.into(),
            loop_count,
            limits,
            redos_limits: RedosLimits::default(),
        })
    }

    /// Borrow the ordered slice of parsing stages.
    pub fn stages(&self) -> &[RegexpChunkParser] {
        &self.stages
    }

    /// Borrow the root tree label.
    pub fn root_label(&self) -> &str {
        &self.root_label
    }

    /// Return the configured grammar loop count.
    pub fn loop_count(&self) -> usize {
        self.loop_count
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Borrow the active [`RedosLimits`].
    pub fn redos_limits(&self) -> &RedosLimits {
        &self.redos_limits
    }
}

impl ChunkParserI for RegexpParser {
    fn parse(&self, tokens: &[(String, String)]) -> Result<ChunkTree> {
        self.limits.check_token_count(tokens.len())?;
        let initial = Tree::new(
            self.root_label.clone(),
            tokens.iter().cloned().map(TreeNode::Leaf).collect(),
        );
        self.parse_tree(&initial)
    }

    fn parse_tree(&self, tree: &ChunkTree) -> Result<ChunkTree> {
        let leaf_count = tree.leaves().len();
        self.limits.check_token_count(leaf_count)?;
        let mut current = tree.clone();
        for _ in 0..self.loop_count {
            for stage in &self.stages {
                current = stage.parse_tree(&current)?;
            }
        }
        Ok(current)
    }
}

impl fmt::Display for RegexpParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "chunk.RegexpParser with {} stages:", self.stages.len())?;
        for stage in &self.stages {
            write!(f, "\n{stage}")?;
        }
        Ok(())
    }
}

fn parse_chunk_grammar(
    grammar: &str,
    root_label: &str,
    limits: ParseLimits,
    redos_limits: RedosLimits,
) -> Result<Vec<RegexpChunkParser>> {
    let mut stages: Vec<RegexpChunkParser> = Vec::new();
    let mut rules: Vec<RegexpChunkRule> = Vec::new();
    let mut lhs: Option<String> = None;

    for raw_line in grammar.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if let Some((stage_lhs, rest)) = split_stage_header(line) {
            flush_stage(
                &mut stages,
                &mut rules,
                lhs.as_deref(),
                root_label,
                limits,
                redos_limits,
            )?;
            lhs = Some(stage_lhs.trim().to_owned());
            line = rest.trim();
        }

        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        rules.push(RegexpChunkRule::from_string_with_limits(
            line,
            redos_limits,
        )?);
    }

    flush_stage(
        &mut stages,
        &mut rules,
        lhs.as_deref(),
        root_label,
        limits,
        redos_limits,
    )?;

    Ok(stages)
}

fn split_stage_header(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'#' {
            return None;
        }
        if bytes[i] == b':' {
            return Some((&line[..i], &line[i + 1..]));
        }
        i += 1;
    }
    None
}

fn flush_stage(
    stages: &mut Vec<RegexpChunkParser>,
    rules: &mut Vec<RegexpChunkRule>,
    lhs: Option<&str>,
    root_label: &str,
    limits: ParseLimits,
    redos_limits: RedosLimits,
) -> Result<()> {
    if rules.is_empty() {
        return Ok(());
    }
    let Some(label) = lhs.filter(|l| !l.is_empty()) else {
        return Err(chunk_err("expected stage marker (eg NP:)"));
    };
    let stage_rules = std::mem::take(rules);
    stages.push(RegexpChunkParser::with_options(
        stage_rules,
        label,
        root_label,
        limits,
        redos_limits,
    )?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tagged(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(w, t)| ((*w).to_owned(), (*t).to_owned()))
            .collect()
    }

    #[test]
    fn tag_pattern_conversion_matches_upstream() {
        assert_eq!(
            tag_pattern2re_pattern("<DT>?<JJ>*<NN>").unwrap(),
            "(<(DT)>)?".to_owned() + "(<(JJ)>)*(<(NN)>)"
        );
        assert_eq!(
            tag_pattern2re_pattern("<NN.*>").unwrap(),
            r"(<(NN[^\{\}<>]* )>)".replace(' ', "")
        );
        assert_eq!(tag_pattern2re_pattern(r"<\.>").unwrap(), r"(<(\.)>)");
        // Unmatched angle brackets rejected.
        assert!(tag_pattern2re_pattern("<DT").is_err());
        assert!(tag_pattern2re_pattern("<<DT>>").is_err());
    }

    #[test]
    fn all_eight_structured_rules_and_custom_rule_parity() {
        let sent = tagged(&[
            ("the", "DT"),
            ("little", "JJ"),
            ("cat", "NN"),
            ("sat", "VBD"),
            ("on", "IN"),
            ("the", "DT"),
            ("mat", "NN"),
            (".", "."),
        ]);
        let base_tree = Tree::new(
            "S".to_owned(),
            sent.iter().cloned().map(TreeNode::Leaf).collect(),
        );

        // 1. Chunk + 2. Strip + 5. Split (upstream demo 4 NP stage)
        let grammar = r"
            NP: {<.*>*}
                }<[\.VI].*>+{
                <.*>}{<DT>
            PP: {<IN><NP>}
            VP: {<VB.*><NP|PP>*}
        ";
        let parser = RegexpParser::new(grammar).unwrap();
        let tree = parser.parse(&sent).unwrap();
        assert_eq!(tree.label(), "S");
        assert_eq!(tree.children().len(), 3); // NP, VP, '.'
        assert_eq!(tree.children()[0].as_node().unwrap().label(), "NP");
        assert_eq!(tree.children()[1].as_node().unwrap().label(), "VP");
        assert_eq!(tree.children()[2].as_leaf().unwrap().0, ".");

        // 3. UnChunk
        let mut cs = ChunkString::new(&base_tree).unwrap();
        RegexpChunkRule::chunk("<DT><JJ><NN>", "chunk np")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        assert!(cs.as_str().starts_with("{<DT><JJ><NN>}"));
        RegexpChunkRule::unchunk("<DT><JJ><NN>", "unchunk")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        assert!(!cs.as_str().contains('{'));

        // 4. Merge
        let mut cs = ChunkString::new(&base_tree).unwrap();
        RegexpChunkRule::chunk("<DT>", "c1")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        RegexpChunkRule::chunk("<JJ>", "c2")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        RegexpChunkRule::merge("<DT>", "<JJ>", "merge")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        assert!(cs.as_str().starts_with("{<DT><JJ>}"));

        // 6. ExpandLeft & 7. ExpandRight
        let mut cs = ChunkString::new(&base_tree).unwrap();
        RegexpChunkRule::chunk("<JJ>", "c_jj")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        RegexpChunkRule::expand_left("<DT>", "<JJ>", "exl")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        RegexpChunkRule::expand_right("<JJ>", "<NN>", "exr")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        assert!(cs.as_str().starts_with("{<DT><JJ><NN>}"));

        // 8. ChunkWithContext
        let mut cs = ChunkString::new(&base_tree).unwrap();
        RegexpChunkRule::chunk_with_context("<DT>", "<JJ>", "<NN>", "ctx")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        assert!(cs.as_str().starts_with("<DT>{<JJ>}<NN>"));

        // 9. Custom
        let mut cs = ChunkString::new(&base_tree).unwrap();
        RegexpChunkRule::custom("(<DT><JJ><NN>)", "{$1}", "custom")
            .unwrap()
            .apply(&mut cs)
            .unwrap();
        assert!(cs.as_str().starts_with("{<DT><JJ><NN>}"));
    }

    #[test]
    fn regexp_parser_enforces_loop_and_redos_limits() {
        let err = RegexpParser::with_options(
            "NP: {<DT><NN>}",
            "S",
            100,
            ParseLimits::default().with_max_chunk_loops(5),
            RedosLimits::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            NltkError::InvalidArgument { parameter, .. } if parameter == "loop"
        ));

        // CWE-1333 adversarial tag pattern with trailing invalid brace must fail linearly.
        let evil = format!("{}{{", "a".repeat(5_000));
        assert!(tag_pattern2re_pattern(&evil).is_err());
    }
}
