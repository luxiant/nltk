//! Pure-Rust bounded XML parser for NLTK data indexes and XML corpora.
//!
//! Parses documents into [`XmlElement`] trees while defending against XXE, entity expansion
//! (billion laughs), DTD declarations, and unbounded document size or element nesting via
//! [`XmlParseConfig`], with zero external XML dependencies.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::xml::{DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH, parse_xml};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let doc = parse_xml(
//!     "<corpus><item id=\"1\">hello</item></corpus>",
//!     DEFAULT_MAX_XML_BYTES,
//!     DEFAULT_MAX_XML_DEPTH,
//! )?;
//! let item = doc.find("item").expect("item element");
//! assert_eq!(item.attr("id"), Some("1"));
//! assert_eq!(item.text_content(), "hello");
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;

use crate::error::{NltkError, Result, SecurityErrorKind};

// DD:DQ-22 — Bound XML input size and element nesting depth to prevent XML DoS attacks.
/// Default maximum byte length accepted by the safe XML parser (8 MiB).
pub const DEFAULT_MAX_XML_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum element nesting depth accepted by the safe XML parser.
pub const DEFAULT_MAX_XML_DEPTH: usize = 32;

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-72 — Configure byte, depth, and opt-in external DOCTYPE policy via XmlParseConfig.
/// Configuration governing resource ceilings and DOCTYPE policy for [`parse_xml_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XmlParseConfig {
    /// Maximum XML document byte length permitted.
    pub max_bytes: usize,
    /// Maximum element nesting depth permitted.
    pub max_depth: usize,
    /// When `true`, safely skip prolog `<!DOCTYPE Name SYSTEM "...">` / `PUBLIC "..." "..."`
    /// declarations that carry no internal subset (`[...]`) without performing any external I/O.
    /// Defaults to `false`, rejecting all `<!DOCTYPE` declarations with [`SecurityErrorKind::UnsafeXml`].
    pub allow_external_doctype: bool,
}

impl Default for XmlParseConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_XML_BYTES,
            max_depth: DEFAULT_MAX_XML_DEPTH,
            allow_external_doctype: false,
        }
    }
}

impl XmlParseConfig {
    /// Create a default [`XmlParseConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the maximum accepted document byte size.
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Override the maximum accepted element nesting depth.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Opt in to skipping subset-free external `<!DOCTYPE ...>` declarations without fetching DTDs.
    pub fn with_allow_external_doctype(mut self, allow: bool) -> Self {
        self.allow_external_doctype = allow;
        self
    }
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-72 — Preserve mixed element and text child ordering via XmlNode.
/// Child node inside an [`XmlElement`], preserving document order for mixed content.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum XmlNode {
    /// Nested child XML element.
    Element(XmlElement),
    /// Decoded character data or CDATA text segment.
    Text(String),
}

// DD:DQ-72 — Expose XmlElement publicly with deterministic attributes and mixed-content nodes.
/// Parsed XML element node with deterministically ordered attributes and child nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlElement {
    /// Element tag name.
    pub name: String,
    /// Attributes sorted deterministically by attribute name.
    pub attributes: BTreeMap<String, String>,
    /// Ordered child elements and text nodes.
    pub nodes: Vec<XmlNode>,
}

impl XmlElement {
    /// Look up an attribute value by name.
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attributes.get(name).map(String::as_str)
    }

    /// Iterate over direct child [`XmlElement`] nodes in document order.
    pub fn children_elements(&self) -> impl Iterator<Item = &XmlElement> {
        self.nodes.iter().filter_map(|node| match node {
            XmlNode::Element(el) => Some(el),
            XmlNode::Text(_) => None,
        })
    }

    /// Return the concatenation of direct child text nodes of this element only.
    pub fn direct_text(&self) -> String {
        let mut out = String::new();
        for node in &self.nodes {
            if let XmlNode::Text(text) = node {
                out.push_str(text);
            }
        }
        out
    }

    /// Collect references to all text nodes in this subtree in document order.
    pub fn text_nodes(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut stack: Vec<&XmlNode> = self.nodes.iter().rev().collect();
        while let Some(node) = stack.pop() {
            match node {
                XmlNode::Text(text) => out.push(text.as_str()),
                XmlNode::Element(el) => {
                    for child in el.nodes.iter().rev() {
                        stack.push(child);
                    }
                }
            }
        }
        out
    }

    /// Concatenate all text content across this element and its descendants in document order.
    pub fn text_content(&self) -> String {
        let mut out = String::new();
        for piece in self.text_nodes() {
            out.push_str(piece);
        }
        out
    }

    // DD:DQ-72 — Support deterministic slash-separated element path queries with `*` wildcards.
    /// Find all descendant elements matching a slash-separated path (for example,
    /// `"PERSONAE/PERSONA"` or `"*/*/*/SPEAKER"`), returning them in document order.
    pub fn find_all<'a>(&'a self, path: &str) -> Vec<&'a XmlElement> {
        let segments: Vec<&str> = path.split('/').collect();
        if segments.is_empty() || segments.iter().any(|seg| seg.is_empty()) {
            return Vec::new();
        }

        let mut current: Vec<&'a XmlElement> = vec![self];
        for seg in segments {
            let mut next = Vec::new();
            for el in current {
                for child in el.children_elements() {
                    if seg == "*" || child.name == seg {
                        next.push(child);
                    }
                }
            }
            current = next;
            if current.is_empty() {
                break;
            }
        }
        current
    }

    /// Find the first descendant element matching a slash-separated path.
    pub fn find<'a>(&'a self, path: &str) -> Option<&'a XmlElement> {
        self.find_all(path).into_iter().next()
    }
}

// DD:DQ-22 — Parse XML strictly in safe Rust while rejecting DTD, ENTITY, and external references.
// DD:DQ-72 — Expose parse_xml and parse_xml_with_config for corpus readers and index loading.
/// Parse an XML document into a single root [`XmlElement`] under byte and depth limits.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] if `max_depth` is
/// `0`, [`NltkError::SecurityViolation`] with
/// [`SecurityErrorKind::UnsafeXml`] if the input exceeds `max_bytes` or `max_depth` or contains
/// DTD/entity declarations, or [`NltkError::Serialization`] if
/// the XML document is malformed.
pub fn parse_xml(input: &str, max_bytes: usize, max_depth: usize) -> Result<XmlElement> {
    parse_xml_with_config(
        input,
        &XmlParseConfig {
            max_bytes,
            max_depth,
            allow_external_doctype: false,
        },
    )
}

/// Parse an XML document into a single root [`XmlElement`] using [`XmlParseConfig`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] if
/// `config.max_depth` is `0`,
/// [`NltkError::SecurityViolation`] with
/// [`SecurityErrorKind::UnsafeXml`] if forbidden DTD/entity constructs appear or byte/depth
/// bounds are exceeded, or [`NltkError::Serialization`] if the
/// XML document is malformed.
pub fn parse_xml_with_config(input: &str, config: &XmlParseConfig) -> Result<XmlElement> {
    if config.max_depth == 0 {
        return Err(NltkError::invalid_argument(
            "max_depth",
            "XML max_depth must be at least 1",
        ));
    }

    if input.len() > config.max_bytes {
        return Err(NltkError::security_violation(
            SecurityErrorKind::UnsafeXml,
            format!(
                "XML document size {} bytes exceeds maximum allowed ({} bytes)",
                input.len(),
                config.max_bytes
            ),
        ));
    }

    if input.bytes().any(|b| b == 0) {
        return Err(NltkError::security_violation(
            SecurityErrorKind::UnsafeXml,
            "XML document must not contain NUL bytes",
        ));
    }

    let trimmed = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    let mut parser = XmlParser {
        src: trimmed,
        pos: 0,
        max_depth: config.max_depth,
        allow_external_doctype: config.allow_external_doctype,
        seen_doctype: false,
    };

    parser.skip_prolog(true)?;

    if parser.is_eof() {
        return Err(NltkError::serialization(
            "xml",
            "XML document contains no root element",
        ));
    }

    let root = parser.parse_element(1)?;
    parser.skip_prolog(false)?;

    if !parser.is_eof() {
        return Err(NltkError::serialization(
            "xml",
            "unexpected trailing content after XML root element",
        ));
    }

    Ok(root)
}

struct XmlParser<'a> {
    src: &'a str,
    pos: usize,
    max_depth: usize,
    allow_external_doctype: bool,
    seen_doctype: bool,
}

impl<'a> XmlParser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_prolog(&mut self, allow_doctype_here: bool) -> Result<()> {
        loop {
            self.skip_whitespace();
            if self.rest().starts_with("<!--") {
                self.skip_comment()?;
            } else if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
            } else if allow_doctype_here
                && self.allow_external_doctype
                && !self.seen_doctype
                && self.starts_with_doctype()
            {
                self.skip_external_doctype()?;
                self.seen_doctype = true;
            } else if self.rest().starts_with("<!") {
                return Err(self.reject_forbidden_declaration());
            } else {
                break;
            }
        }
        Ok(())
    }

    fn starts_with_doctype(&self) -> bool {
        let rest = self.rest();
        if rest.len() < "<!DOCTYPE".len() {
            return false;
        }
        let Some(prefix) = rest.get(.."<!DOCTYPE".len()) else {
            return false;
        };
        if !prefix.eq_ignore_ascii_case("<!DOCTYPE") {
            return false;
        }
        matches!(
            rest["<!DOCTYPE".len()..].chars().next(),
            Some(' ' | '\t' | '\n' | '\r')
        )
    }

    // DD:DQ-22 — Reject any internal DTD subset or entity declaration even under opt-in external DOCTYPE skipping.
    // DD:DQ-88 — Skip subset-free external DOCTYPE headers used by PropBank, VerbNet, and NomBank without external I/O.
    fn skip_external_doctype(&mut self) -> Result<()> {
        self.pos += "<!DOCTYPE".len();
        let before_ws = self.pos;
        self.skip_whitespace();
        if self.pos == before_ws {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "malformed XML DOCTYPE declaration",
            ));
        }

        let _root_name = self.parse_name().map_err(|_| {
            NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "invalid root name in XML DOCTYPE declaration",
            )
        })?;
        self.skip_whitespace();

        if self.rest().starts_with('>') {
            self.pos += 1;
            return Ok(());
        }

        if self.rest().starts_with('[') {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "internal DTD subset `[...]` in XML DOCTYPE is forbidden",
            ));
        }

        if self.consume_ascii_keyword("SYSTEM") {
            let ws_before = self.pos;
            self.skip_whitespace();
            if self.pos == ws_before {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::UnsafeXml,
                    "malformed SYSTEM literal in XML DOCTYPE declaration",
                ));
            }
            self.skip_doctype_quoted_literal()?;
        } else if self.consume_ascii_keyword("PUBLIC") {
            let ws_before = self.pos;
            self.skip_whitespace();
            if self.pos == ws_before {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::UnsafeXml,
                    "malformed PUBLIC literal in XML DOCTYPE declaration",
                ));
            }
            self.skip_doctype_quoted_literal()?;
            let ws_mid = self.pos;
            self.skip_whitespace();
            if self.pos == ws_mid {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::UnsafeXml,
                    "missing SYSTEM literal after PUBLIC in XML DOCTYPE declaration",
                ));
            }
            self.skip_doctype_quoted_literal()?;
        } else {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "unsupported token in XML DOCTYPE declaration",
            ));
        }

        self.skip_whitespace();
        if self.rest().starts_with('>') {
            self.pos += 1;
            Ok(())
        } else {
            Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "internal DTD subset or trailing markup in XML DOCTYPE is forbidden",
            ))
        }
    }

    fn consume_ascii_keyword(&mut self, keyword: &str) -> bool {
        let Some(slice) = self.rest().get(..keyword.len()) else {
            return false;
        };
        if slice == keyword {
            self.pos += keyword.len();
            true
        } else {
            false
        }
    }

    fn skip_doctype_quoted_literal(&mut self) -> Result<()> {
        let Some(quote) = self.rest().chars().next() else {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "unterminated XML DOCTYPE literal",
            ));
        };
        if quote != '"' && quote != '\'' {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "XML DOCTYPE external identifier must be quoted",
            ));
        }
        self.pos += 1;
        let Some(end) = self.rest().find(quote) else {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "unterminated XML DOCTYPE literal",
            ));
        };
        self.pos += end + 1;
        Ok(())
    }

    fn skip_comment(&mut self) -> Result<()> {
        self.pos += "<!--".len();
        let Some(end) = self.rest().find("-->") else {
            return Err(NltkError::serialization("xml", "unterminated XML comment"));
        };
        if self.rest()[..end].contains("--") {
            return Err(NltkError::serialization(
                "xml",
                "XML comment must not contain `--`",
            ));
        }
        self.pos += end + "-->".len();
        Ok(())
    }

    fn skip_processing_instruction(&mut self) -> Result<()> {
        self.pos += "<?".len();
        let Some(end) = self.rest().find("?>") else {
            return Err(NltkError::serialization(
                "xml",
                "unterminated XML processing instruction",
            ));
        };
        self.pos += end + "?>".len();
        Ok(())
    }

    fn reject_forbidden_declaration(&self) -> NltkError {
        let preview = self.rest();
        let upper_prefix: String = preview
            .chars()
            .take(16)
            .collect::<String>()
            .to_ascii_uppercase();
        let kind_label = if upper_prefix.starts_with("<!DOCTYPE") {
            "<!DOCTYPE"
        } else if upper_prefix.starts_with("<!ENTITY") {
            "<!ENTITY"
        } else if upper_prefix.starts_with("<!ELEMENT") {
            "<!ELEMENT"
        } else if upper_prefix.starts_with("<!ATTLIST") {
            "<!ATTLIST"
        } else {
            "<!"
        };
        NltkError::security_violation(
            SecurityErrorKind::UnsafeXml,
            format!("forbidden XML markup declaration `{kind_label}`"),
        )
    }

    fn parse_element(&mut self, depth: usize) -> Result<XmlElement> {
        if depth > self.max_depth {
            return Err(NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                format!(
                    "XML element nesting depth exceeds maximum allowed ({})",
                    self.max_depth
                ),
            ));
        }

        if !self.rest().starts_with('<') {
            return Err(NltkError::serialization(
                "xml",
                "expected `<` to start XML element",
            ));
        }
        if self.rest().starts_with("<!") {
            return Err(self.reject_forbidden_declaration());
        }
        self.pos += 1;

        let name = self.parse_name()?;
        let mut attributes = BTreeMap::new();

        loop {
            self.skip_whitespace();
            if self.rest().starts_with("/>") {
                self.pos += 2;
                return Ok(XmlElement {
                    name,
                    attributes,
                    nodes: Vec::new(),
                });
            }
            if self.rest().starts_with('>') {
                self.pos += 1;
                break;
            }
            if self.is_eof() {
                return Err(NltkError::serialization(
                    "xml",
                    format!("unterminated opening tag `<{name}>`"),
                ));
            }

            let attr_name = self.parse_name()?;
            self.skip_whitespace();
            if !self.rest().starts_with('=') {
                return Err(NltkError::serialization(
                    "xml",
                    format!("expected `=` after attribute `{attr_name}` in `<{name}>`"),
                ));
            }
            self.pos += 1;
            self.skip_whitespace();
            let attr_value = self.parse_attr_value()?;
            if attributes.insert(attr_name.clone(), attr_value).is_some() {
                return Err(NltkError::serialization(
                    "xml",
                    format!("duplicate attribute `{attr_name}` in `<{name}>`"),
                ));
            }
        }

        let mut nodes = Vec::new();

        loop {
            if self.is_eof() {
                return Err(NltkError::serialization(
                    "xml",
                    format!("unclosed XML element `<{name}>`"),
                ));
            }
            if self.rest().starts_with("</") {
                self.pos += 2;
                let close_name = self.parse_name()?;
                self.skip_whitespace();
                if !self.rest().starts_with('>') {
                    return Err(NltkError::serialization(
                        "xml",
                        format!("expected `>` to close `</{close_name}>`"),
                    ));
                }
                self.pos += 1;
                if close_name != name {
                    return Err(NltkError::serialization(
                        "xml",
                        format!("mismatched closing tag `</{close_name}>` for `<{name}>`"),
                    ));
                }
                break;
            } else if self.rest().starts_with("<!--") {
                self.skip_comment()?;
            } else if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
            } else if self.rest().starts_with("<![CDATA[") {
                let cdata = self.parse_cdata()?;
                push_text_node(&mut nodes, cdata);
            } else if self.rest().starts_with("<!") {
                return Err(self.reject_forbidden_declaration());
            } else if self.rest().starts_with('<') {
                nodes.push(XmlNode::Element(self.parse_element(depth + 1)?));
            } else {
                let next_lt = self.rest().find('<').unwrap_or(self.rest().len());
                let raw_text = &self.rest()[..next_lt];
                self.pos += next_lt;
                let decoded = decode_entities(raw_text)?;
                push_text_node(&mut nodes, decoded);
            }
        }

        Ok(XmlElement {
            name,
            attributes,
            nodes,
        })
    }

    fn parse_cdata(&mut self) -> Result<String> {
        self.pos += "<![CDATA[".len();
        let Some(end) = self.rest().find("]]>") else {
            return Err(NltkError::serialization(
                "xml",
                "unterminated CDATA section",
            ));
        };
        let content = self.rest()[..end].to_owned();
        self.pos += end + "]]>".len();
        Ok(content)
    }

    fn parse_name(&mut self) -> Result<String> {
        let mut chars = self.rest().char_indices();
        let Some((_, first)) = chars.next() else {
            return Err(NltkError::serialization(
                "xml",
                "unexpected end of XML name",
            ));
        };
        if !is_xml_name_start(first) {
            return Err(NltkError::serialization(
                "xml",
                format!("invalid XML name starting with `{first}`"),
            ));
        }

        let mut end = first.len_utf8();
        for (idx, ch) in chars {
            if is_xml_name_char(ch) {
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }

        let name = self.rest()[..end].to_owned();
        self.pos += end;
        Ok(name)
    }

    fn parse_attr_value(&mut self) -> Result<String> {
        let Some(quote) = self.rest().chars().next() else {
            return Err(NltkError::serialization(
                "xml",
                "unexpected end of XML attribute value",
            ));
        };
        if quote != '"' && quote != '\'' {
            return Err(NltkError::serialization(
                "xml",
                "XML attribute value must be quoted with `\"` or `'`",
            ));
        }
        self.pos += 1;

        let Some(end) = self.rest().find(quote) else {
            return Err(NltkError::serialization(
                "xml",
                "unterminated XML attribute value",
            ));
        };
        let raw = &self.rest()[..end];
        if raw.contains('<') {
            return Err(NltkError::serialization(
                "xml",
                "unescaped `<` is not allowed in XML attribute value",
            ));
        }
        self.pos += end + 1;
        decode_entities(raw)
    }
}

fn push_text_node(nodes: &mut Vec<XmlNode>, text: String) {
    if text.is_empty() {
        return;
    }
    if let Some(XmlNode::Text(prev)) = nodes.last_mut() {
        prev.push_str(&text);
    } else {
        nodes.push(XmlNode::Text(text));
    }
}

fn is_xml_name_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_' || ch == ':'
}

fn is_xml_name_char(ch: char) -> bool {
    is_xml_name_start(ch) || ch.is_ascii_digit() || ch == '-' || ch == '.'
}

fn decode_entities(raw: &str) -> Result<String> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }

    let mut out = String::with_capacity(raw.len());
    let mut cursor = 0;

    while let Some(rel_amp) = raw[cursor..].find('&') {
        let amp_idx = cursor + rel_amp;
        out.push_str(&raw[cursor..amp_idx]);

        let after_amp = &raw[amp_idx + 1..];
        let Some(semi_rel) = after_amp.find(';') else {
            return Err(NltkError::serialization(
                "xml",
                "unterminated XML entity reference",
            ));
        };
        let entity = &after_amp[..semi_rel];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            numeric if numeric.starts_with('#') => {
                let ch = decode_numeric_char_ref(&numeric[1..])?;
                out.push(ch);
            }
            unknown => {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::UnsafeXml,
                    format!("unsupported or external XML entity reference `&{unknown};`"),
                ));
            }
        }
        cursor = amp_idx + 1 + semi_rel + 1;
    }

    out.push_str(&raw[cursor..]);
    Ok(out)
}

fn decode_numeric_char_ref(body: &str) -> Result<char> {
    let code_point = if let Some(hex) = body.strip_prefix('x').or_else(|| body.strip_prefix('X')) {
        if hex.is_empty() || hex.len() > 8 {
            return Err(NltkError::serialization(
                "xml",
                format!("invalid hexadecimal character reference `&#{body};`"),
            ));
        }
        u32::from_str_radix(hex, 16).map_err(|_| {
            NltkError::serialization(
                "xml",
                format!("invalid hexadecimal character reference `&#{body};`"),
            )
        })?
    } else {
        if body.is_empty() || body.len() > 10 {
            return Err(NltkError::serialization(
                "xml",
                format!("invalid decimal character reference `&#{body};`"),
            ));
        }
        body.parse::<u32>().map_err(|_| {
            NltkError::serialization(
                "xml",
                format!("invalid decimal character reference `&#{body};`"),
            )
        })?
    };

    if code_point == 0 {
        return Err(NltkError::security_violation(
            SecurityErrorKind::UnsafeXml,
            "NUL character reference is forbidden in XML",
        ));
    }

    let valid_xml_char = matches!(
        code_point,
        0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    );
    if !valid_xml_char {
        return Err(NltkError::serialization(
            "xml",
            format!("character reference `&#{body};` is not a valid XML character"),
        ));
    }

    char::from_u32(code_point).ok_or_else(|| {
        NltkError::serialization(
            "xml",
            format!("character reference `&#{body};` is not a valid Unicode scalar"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_prolog_processing_instructions_comments_and_entities() {
        let doc = r#"<?xml version="1.0"?>
<?xml-stylesheet href="index.xsl" type="text/xsl"?>
<!-- Sample NLTK index -->
<nltk_data>
  <packages>
    <package id="cess_cat" name="Mart&#237; &amp; Taul&#xe9; &lt;2007&gt;" unzip="1" />
  </packages>
</nltk_data>"#;

        let root = parse_xml(doc, DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH).unwrap();
        assert_eq!(root.name, "nltk_data");
        let sections: Vec<&XmlElement> = root.children_elements().collect();
        assert_eq!(sections.len(), 1);
        let pkgs: Vec<&XmlElement> = sections[0].children_elements().collect();
        let pkg = pkgs[0];
        assert_eq!(pkg.attr("id"), Some("cess_cat"));
        assert_eq!(pkg.attr("name"), Some("Mart\u{00ed} & Taul\u{00e9} <2007>"));
    }

    #[test]
    fn preserves_mixed_content_cdata_and_path_queries() {
        let doc = r#"<PLAY>
  <TITLE>A Midsummer Night&apos;s Dream</TITLE>
  <PERSONAE>
    <PERSONA>THESEUS, Duke of Athens.</PERSONA>
  </PERSONAE>
  <ACT><SCENE><SPEECH><SPEAKER>PUCK</SPEAKER><LINE>Lord, <![CDATA[<what>]]> <EM>fools</EM> these mortals be!</LINE></SPEECH></SCENE></ACT>
</PLAY>"#;
        let root = parse_xml_with_config(doc, &XmlParseConfig::default()).unwrap();
        assert_eq!(
            root.find("TITLE").map(XmlElement::text_content).as_deref(),
            Some("A Midsummer Night's Dream")
        );
        let personae: Vec<String> = root
            .find_all("PERSONAE/PERSONA")
            .into_iter()
            .map(XmlElement::text_content)
            .collect();
        assert_eq!(personae, vec!["THESEUS, Duke of Athens."]);
        let speakers: Vec<String> = root
            .find_all("*/*/*/SPEAKER")
            .into_iter()
            .map(XmlElement::text_content)
            .collect();
        assert_eq!(speakers, vec!["PUCK"]);
        let line = root.find("ACT/SCENE/SPEECH/LINE").unwrap();
        assert_eq!(line.text_content(), "Lord, <what> fools these mortals be!");
        assert_eq!(line.nodes.len(), 3);
    }

    #[test]
    fn rejects_doctype_entity_external_ref_size_and_depth_attacks() {
        let attacks = [
            r#"<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><root>&xxe;</root>"#,
            r#"<!ENTITY a "lol"><root/>"#,
            r#"<!ELEMENT root ANY><root/>"#,
            r#"<!ATTLIST root a CDATA "v"><root/>"#,
            r#"<root>&custom_entity;</root>"#,
            r#"<root>&#0;</root>"#,
        ];

        for bad in attacks {
            let err = parse_xml(bad, DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH).unwrap_err();
            assert!(
                matches!(
                    err,
                    NltkError::SecurityViolation {
                        kind: SecurityErrorKind::UnsafeXml,
                        ..
                    }
                ),
                "expected UnsafeXml for `{bad}`, got {err:?}"
            );
        }

        // Size limit violation.
        let size_err = parse_xml("<root>abcdef</root>", 8, DEFAULT_MAX_XML_DEPTH).unwrap_err();
        assert!(matches!(
            size_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            }
        ));

        // Depth limit violation.
        let deep_err =
            parse_xml("<a><b><c><d/></c></b></a>", DEFAULT_MAX_XML_BYTES, 3).unwrap_err();
        assert!(matches!(
            deep_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            }
        ));
    }

    #[test]
    fn opt_in_external_doctype_skips_subset_free_header_and_blocks_internal_subset() {
        let doc = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE frameset SYSTEM "frameset.dtd">
<frameset><predicate lemma="turn"><roleset id="turn.01"/></predicate></frameset>"#;

        // Default config continues to reject all DOCTYPE declarations.
        let default_err = parse_xml_with_config(doc, &XmlParseConfig::default()).unwrap_err();
        assert!(matches!(
            default_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeXml,
                ..
            }
        ));

        // Opt-in config skips subset-free external DOCTYPE without external I/O.
        let opt_in = XmlParseConfig::default().with_allow_external_doctype(true);
        let root = parse_xml_with_config(doc, &opt_in).unwrap();
        assert_eq!(root.name, "frameset");
        assert_eq!(
            root.find("predicate/roleset").and_then(|e| e.attr("id")),
            Some("turn.01")
        );

        // Even with opt-in enabled, internal subsets, ENTITY declarations, and custom entities remain blocked.
        let still_forbidden = [
            r#"<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><root>&xxe;</root>"#,
            r#"<!DOCTYPE foo SYSTEM "foo.dtd" [<!ENTITY a "b">]><root/>"#,
            r#"<!DOCTYPE foo SYSTEM "foo.dtd"><root>&custom;</root>"#,
            r#"<!DOCTYPE foo SYSTEM "foo.dtd"><root><!ENTITY a "b"/></root>"#,
        ];
        for bad in still_forbidden {
            let err = parse_xml_with_config(bad, &opt_in).unwrap_err();
            assert!(
                matches!(
                    err,
                    NltkError::SecurityViolation {
                        kind: SecurityErrorKind::UnsafeXml,
                        ..
                    }
                ),
                "expected UnsafeXml under opt-in for `{bad}`, got {err:?}"
            );
        }
    }
}
