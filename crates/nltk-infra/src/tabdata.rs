//! Pure standard-library TSV (`tabdata`) encoding and decoding utilities.
//!
//! Provides deterministic table, line-list, `BTreeSet`, and `BTreeMap` TSV codecs matching
//! Python `nltk.tabdata` without external dependencies. Domain-specific model codecs such as
//! `MaxentEncoder`, `MaxentDecoder`, and `PunktDecoder` live in higher-layer crates.
//!
//! # Examples
//!
//! ```rust
//! use std::collections::BTreeMap;
//! use nltk_resf_infra::tabdata::{decode_string_map, encode_string_map};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let mut map = BTreeMap::new();
//! map.insert("cat".to_owned(), "NN".to_owned());
//! map.insert("run".to_owned(), "VB".to_owned());
//! let encoded = encode_string_map(&map)?;
//! assert_eq!(decode_string_map(&encoded)?, map);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{NltkError, Result};

// DD:DQ-18 — Implement tabdata strictly with the Rust standard library and zero external crates.
fn reject_field_delimiters(field: &str) -> Result<()> {
    if field.contains('\t') || field.contains('\n') || field.contains('\r') {
        return Err(NltkError::serialization(
            "tabdata",
            "TSV field must not contain tab (`\\t`) or newline (`\\n`, `\\r`) characters",
        ));
    }
    Ok(())
}

fn reject_line_breaks(line: &str) -> Result<()> {
    if line.contains('\n') || line.contains('\r') {
        return Err(NltkError::serialization(
            "tabdata",
            "tabdata line must not contain newline (`\\n`, `\\r`) characters",
        ));
    }
    Ok(())
}

fn normalize_text_lines(input: &str) -> Result<Vec<String>> {
    if input.is_empty() {
        return Ok(Vec::new());
    }

    let normalized = input.replace("\r\n", "\n");
    let trimmed = normalized.strip_suffix('\n').unwrap_or(&normalized);
    if trimmed.contains('\r') {
        return Err(NltkError::serialization(
            "tabdata",
            "standalone carriage return (`\\r`) is not allowed in tabdata input",
        ));
    }

    Ok(trimmed.split('\n').map(ToOwned::to_owned).collect())
}

// DD:DQ-18 — Encode a single TSV row separated by `\t` while rejecting delimiter characters.
/// Encode a single tab-separated row.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any field contains
/// `'\t'`, `'\n'`, or `'\r'`.
pub fn encode_row<S: AsRef<str>>(fields: &[S]) -> Result<String> {
    let mut out = String::new();
    for (idx, field) in fields.iter().enumerate() {
        let text = field.as_ref();
        reject_field_delimiters(text)?;
        if idx > 0 {
            out.push('\t');
        }
        out.push_str(text);
    }
    Ok(out)
}

// DD:DQ-18 — Decode a single TSV row by splitting on `\t` after stripping one trailing newline.
/// Decode a single tab-separated row.
///
/// Strips a single trailing `\r\n` or `\n` if present.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if embedded newline
/// or carriage-return characters remain inside the row.
pub fn decode_row(line: &str) -> Result<Vec<String>> {
    let stripped = line
        .strip_suffix("\r\n")
        .or_else(|| line.strip_suffix('\n'))
        .unwrap_or(line);
    reject_line_breaks(stripped)?;
    Ok(stripped.split('\t').map(ToOwned::to_owned).collect())
}

// DD:DQ-18 — Encode a multi-row TSV table separated by `\n`.
/// Encode a table of rows into a `\n`-delimited TSV string.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any cell contains
/// `'\t'`, `'\n'`, or `'\r'`.
pub fn encode_table<R: AsRef<[S]>, S: AsRef<str>>(rows: &[R]) -> Result<String> {
    let mut encoded_rows = Vec::with_capacity(rows.len());
    for row in rows {
        encoded_rows.push(encode_row(row.as_ref())?);
    }
    Ok(encoded_rows.join("\n"))
}

// DD:DQ-18 — Decode a TSV table with deterministic CRLF normalization and empty-input handling.
/// Decode a TSV table into a vector of rows.
///
/// Returns an empty `Vec` for empty input (`""`), normalizes `\r\n` to `\n`, and removes at most
/// one trailing `\n`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if `input` contains a
/// standalone `\r` character.
pub fn decode_table(input: &str) -> Result<Vec<Vec<String>>> {
    let lines = normalize_text_lines(input)?;
    let mut rows = Vec::with_capacity(lines.len());
    for line in lines {
        rows.push(decode_row(&line)?);
    }
    Ok(rows)
}

// DD:DQ-18 — Provide deterministic line-list serialization matching TabEncoder::list2txt.
/// Encode a sequence of lines separated by `\n`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any line contains
/// `'\n'` or `'\r'`.
pub fn encode_lines<S: AsRef<str>>(lines: &[S]) -> Result<String> {
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let text = line.as_ref();
        reject_line_breaks(text)?;
        out.push(text);
    }
    Ok(out.join("\n"))
}

// DD:DQ-18 — Provide line-list decoding matching TabDecoder::txt2list.
/// Decode newline-delimited lines from `input`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if `input` contains a
/// standalone `\r` character.
pub fn decode_lines(input: &str) -> Result<Vec<String>> {
    normalize_text_lines(input)
}

// DD:F-3 — Serialize string sets in deterministic BTreeSet order.
// DD:DQ-18 — Provide deterministic set serialization matching TabEncoder::set2txt.
/// Encode a `BTreeSet<String>` deterministically as `\n`-separated lines.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any entry contains
/// `'\n'` or `'\r'`.
pub fn encode_string_set(values: &BTreeSet<String>) -> Result<String> {
    let items: Vec<&str> = values.iter().map(String::as_str).collect();
    encode_lines(&items)
}

// DD:DQ-18 — Decode newline-delimited lines into a deterministic BTreeSet.
/// Decode newline-delimited lines into a `BTreeSet<String>`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if `input` contains a
/// standalone `\r` character.
pub fn decode_string_set(input: &str) -> Result<BTreeSet<String>> {
    let lines = decode_lines(input)?;
    Ok(lines.into_iter().collect())
}

// DD:F-3 — Serialize string maps in deterministic BTreeMap key order.
// DD:DQ-18 — Provide deterministic two-column TSV map serialization matching TabEncoder::dict2tab.
/// Encode a `BTreeMap<String, String>` deterministically as a two-column TSV table.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any key or value
/// contains `'\t'`, `'\n'`, or `'\r'`.
pub fn encode_string_map(map: &BTreeMap<String, String>) -> Result<String> {
    let mut rows = Vec::with_capacity(map.len());
    for (k, v) in map {
        rows.push(encode_row(&[k.as_str(), v.as_str()])?);
    }
    Ok(rows.join("\n"))
}

// DD:DQ-18 — Decode two-column TSV maps while rejecting malformed column counts.
/// Decode a two-column TSV string into a `BTreeMap<String, String>`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any row does not
/// contain exactly two columns or if `input` contains a standalone `\r`.
pub fn decode_string_map(input: &str) -> Result<BTreeMap<String, String>> {
    let rows = decode_table(input)?;
    let mut out = BTreeMap::new();
    for (idx, row) in rows.into_iter().enumerate() {
        if row.len() != 2 {
            return Err(NltkError::serialization(
                "tabdata",
                format!(
                    "expected exactly 2 columns at row {}, found {}",
                    idx + 1,
                    row.len()
                ),
            ));
        }
        let mut iter = row.into_iter();
        // INVARIANT: `row.len() == 2` was checked immediately above.
        let key = iter.next().expect("two-column row contains key");
        // INVARIANT: `row.len() == 2` was checked immediately above.
        let val = iter.next().expect("two-column row contains value");
        out.insert(key, val);
    }
    Ok(out)
}

// DD:F-3 — Serialize string-to-integer maps in deterministic BTreeMap key order.
// DD:DQ-18 — Provide deterministic integer-value TSV map encoding matching TabEncoder::ivdict2tab.
/// Encode a `BTreeMap<String, i64>` deterministically as a two-column TSV table.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any key contains
/// `'\t'`, `'\n'`, or `'\r'`.
pub fn encode_int_map(map: &BTreeMap<String, i64>) -> Result<String> {
    let mut rows = Vec::with_capacity(map.len());
    for (k, v) in map {
        let val_str = v.to_string();
        rows.push(encode_row(&[k.as_str(), val_str.as_str()])?);
    }
    Ok(rows.join("\n"))
}

// DD:DQ-18 — Decode integer-value TSV maps while rejecting invalid columns or integers.
/// Decode a two-column TSV string into a `BTreeMap<String, i64>`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if any row does not
/// contain two columns, if a value fails `i64` parsing, or if `input` contains a standalone `\r`.
pub fn decode_int_map(input: &str) -> Result<BTreeMap<String, i64>> {
    let rows = decode_table(input)?;
    let mut out = BTreeMap::new();
    for (idx, row) in rows.into_iter().enumerate() {
        if row.len() != 2 {
            return Err(NltkError::serialization(
                "tabdata",
                format!(
                    "expected exactly 2 columns at row {}, found {}",
                    idx + 1,
                    row.len()
                ),
            ));
        }
        let mut iter = row.into_iter();
        // INVARIANT: `row.len() == 2` was checked immediately above.
        let key = iter.next().expect("two-column row contains key");
        // INVARIANT: `row.len() == 2` was checked immediately above.
        let raw_val = iter.next().expect("two-column row contains value");
        let parsed = raw_val.parse::<i64>().map_err(|err| {
            NltkError::serialization(
                "tabdata",
                format!(
                    "invalid integer value `{raw_val}` at row {}: {err}",
                    idx + 1
                ),
            )
        })?;
        out.insert(key, parsed);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_and_table_roundtrip_and_crlf_normalization() {
        assert_eq!(decode_table("").unwrap(), Vec::<Vec<String>>::new());
        assert_eq!(encode_table::<Vec<&str>, &str>(&[]).unwrap(), "");

        let rows = vec![vec!["en", "english", "1"], vec!["fr", "french", "2"]];
        let encoded = encode_table(&rows).unwrap();
        assert_eq!(encoded, "en\tenglish\t1\nfr\tfrench\t2");
        assert_eq!(
            decode_table(&encoded).unwrap(),
            vec![
                vec!["en".to_owned(), "english".to_owned(), "1".to_owned()],
                vec!["fr".to_owned(), "french".to_owned(), "2".to_owned()],
            ]
        );

        // Trailing single CRLF is normalized and stripped.
        assert_eq!(
            decode_table("a\tb\r\nc\td\r\n").unwrap(),
            vec![
                vec!["a".to_owned(), "b".to_owned()],
                vec!["c".to_owned(), "d".to_owned()],
            ]
        );

        // Standalone CR is rejected.
        assert!(matches!(
            decode_table("a\tb\rc\td"),
            Err(NltkError::Serialization { .. })
        ));
    }

    #[test]
    fn encode_row_rejects_delimiter_and_newline_characters() {
        for bad in ["a\tb", "a\nb", "a\rb"] {
            let err = encode_row(&[bad]).unwrap_err();
            assert!(matches!(err, NltkError::Serialization { .. }));
        }
        assert!(matches!(
            decode_row("a\nb"),
            Err(NltkError::Serialization { .. })
        ));
    }

    #[test]
    fn deterministic_lines_set_and_map_helpers() {
        let lines = vec!["alpha", "beta"];
        let encoded_lines = encode_lines(&lines).unwrap();
        assert_eq!(encoded_lines, "alpha\nbeta");
        assert_eq!(
            decode_lines("alpha\r\nbeta\r\n").unwrap(),
            vec!["alpha".to_owned(), "beta".to_owned()]
        );

        let set = BTreeSet::from(["z".to_owned(), "a".to_owned(), "m".to_owned()]);
        let encoded_set = encode_string_set(&set).unwrap();
        assert_eq!(encoded_set, "a\nm\nz");
        assert_eq!(decode_string_set(&encoded_set).unwrap(), set);

        let smap = BTreeMap::from([
            ("k2".to_owned(), "v2".to_owned()),
            ("k1".to_owned(), "v1".to_owned()),
        ]);
        let encoded_smap = encode_string_map(&smap).unwrap();
        assert_eq!(encoded_smap, "k1\tv1\nk2\tv2");
        assert_eq!(decode_string_map(&encoded_smap).unwrap(), smap);

        let imap = BTreeMap::from([("b".to_owned(), -3), ("a".to_owned(), 42)]);
        let encoded_imap = encode_int_map(&imap).unwrap();
        assert_eq!(encoded_imap, "a\t42\nb\t-3");
        assert_eq!(decode_int_map(&encoded_imap).unwrap(), imap);
    }

    #[test]
    fn malformed_column_count_and_non_integer_return_errors() {
        assert!(matches!(
            decode_string_map("only_one_col"),
            Err(NltkError::Serialization { .. })
        ));
        assert!(matches!(
            decode_string_map("a\tb\tc"),
            Err(NltkError::Serialization { .. })
        ));
        assert!(matches!(
            decode_int_map("count\tnot_an_int"),
            Err(NltkError::Serialization { .. })
        ));
    }
}
