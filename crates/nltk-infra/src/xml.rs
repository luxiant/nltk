//! Pure-Rust safe lightweight XML parser for NLTK data index documents.
//!
//! Defends against XXE, entity expansion (billion laughs), DTD declarations, and unbounded
//! document size or element nesting without depending on external XML crates.

use std::collections::BTreeMap;

use crate::error::{NltkError, Result, SecurityErrorKind};

// DD:DQ-22 — Bound XML input size and element nesting depth to prevent XML DoS attacks.
/// Default maximum byte length accepted by the internal safe XML parser (8 MiB).
pub const DEFAULT_MAX_XML_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum element nesting depth accepted by the internal safe XML parser.
pub const DEFAULT_MAX_XML_DEPTH: usize = 32;

/// Parsed XML element node with deterministically ordered attributes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct XmlElement {
    pub(crate) name: String,
    pub(crate) attributes: BTreeMap<String, String>,
    pub(crate) children: Vec<XmlElement>,
    pub(crate) text: String,
}

// DD:DQ-22 — Parse XML strictly in safe Rust while rejecting DTD, ENTITY, and external references.
/// Parse an XML document into a single root [`XmlElement`] under byte and depth limits.
pub(crate) fn parse_xml(input: &str, max_bytes: usize, max_depth: usize) -> Result<XmlElement> {
    if input.len() > max_bytes {
        return Err(NltkError::security_violation(
            SecurityErrorKind::UnsafeXml,
            format!(
                "XML document size {} bytes exceeds maximum allowed ({max_bytes} bytes)",
                input.len()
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
        max_depth,
    };

    parser.skip_prolog()?;

    if parser.is_eof() {
        return Err(NltkError::serialization(
            "xml",
            "XML document contains no root element",
        ));
    }

    let root = parser.parse_element(1)?;
    parser.skip_prolog()?;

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

    fn skip_prolog(&mut self) -> Result<()> {
        loop {
            self.skip_whitespace();
            if self.rest().starts_with("<!--") {
                self.skip_comment()?;
            } else if self.rest().starts_with("<?") {
                self.skip_processing_instruction()?;
            } else if self.rest().starts_with("<!") {
                return Err(self.reject_forbidden_declaration());
            } else {
                break;
            }
        }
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
                    children: Vec::new(),
                    text: String::new(),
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

        let mut children = Vec::new();
        let mut text = String::new();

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
                text.push_str(&cdata);
            } else if self.rest().starts_with("<!") {
                return Err(self.reject_forbidden_declaration());
            } else if self.rest().starts_with('<') {
                children.push(self.parse_element(depth + 1)?);
            } else {
                let next_lt = self.rest().find('<').unwrap_or(self.rest().len());
                let raw_text = &self.rest()[..next_lt];
                self.pos += next_lt;
                let decoded = decode_entities(raw_text)?;
                text.push_str(&decoded);
            }
        }

        Ok(XmlElement {
            name,
            attributes,
            children,
            text,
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
        assert_eq!(root.children.len(), 1);
        let pkg = &root.children[0].children[0];
        assert_eq!(
            pkg.attributes.get("id").map(String::as_str),
            Some("cess_cat")
        );
        assert_eq!(
            pkg.attributes.get("name").map(String::as_str),
            Some("Mart\u{00ed} & Taul\u{00e9} <2007>")
        );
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
}
