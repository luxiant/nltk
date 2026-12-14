//! Pure-Rust safe character encoding decoders for NLTK corpus files.
//!
//! Decodes corpus byte streams without external encoding libraries across 9 encodings
//! ([`CorpusEncoding`]) and supports per-file pattern overrides via [`EncodingSpec`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_corpus::encoding::CorpusEncoding;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let enc = CorpusEncoding::from_name("iso-8859-15")?;
//! assert_eq!(enc.decode_bytes(&[0xA4])?, "€");
//! assert_eq!(CorpusEncoding::Utf8.decode_bytes(b"hello")?, "hello");
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;

use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result};

use crate::jis0208::JIS0208_TO_UCS2;

#[rustfmt::skip]
const WINDOWS_1252_HIGH: [u16; 128] = [
    0x20AC, 0x0000, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
    0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x0000, 0x017D, 0x0000,
    0x0000, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x0000, 0x017E, 0x0178,
    0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7,
    0x00A8, 0x00A9, 0x00AA, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF,
    0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5, 0x00B6, 0x00B7,
    0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF,
    0x00C0, 0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7,
    0x00C8, 0x00C9, 0x00CA, 0x00CB, 0x00CC, 0x00CD, 0x00CE, 0x00CF,
    0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6, 0x00D7,
    0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF,
    0x00E0, 0x00E1, 0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7,
    0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC, 0x00ED, 0x00EE, 0x00EF,
    0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
    0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
];

#[rustfmt::skip]
const ISO_8859_2_HIGH: [u16; 128] = [
    0x0080, 0x0081, 0x0082, 0x0083, 0x0084, 0x0085, 0x0086, 0x0087,
    0x0088, 0x0089, 0x008A, 0x008B, 0x008C, 0x008D, 0x008E, 0x008F,
    0x0090, 0x0091, 0x0092, 0x0093, 0x0094, 0x0095, 0x0096, 0x0097,
    0x0098, 0x0099, 0x009A, 0x009B, 0x009C, 0x009D, 0x009E, 0x009F,
    0x00A0, 0x0104, 0x02D8, 0x0141, 0x00A4, 0x013D, 0x015A, 0x00A7,
    0x00A8, 0x0160, 0x015E, 0x0164, 0x0179, 0x00AD, 0x017D, 0x017B,
    0x00B0, 0x0105, 0x02DB, 0x0142, 0x00B4, 0x013E, 0x015B, 0x02C7,
    0x00B8, 0x0161, 0x015F, 0x0165, 0x017A, 0x02DD, 0x017E, 0x017C,
    0x0154, 0x00C1, 0x00C2, 0x0102, 0x00C4, 0x0139, 0x0106, 0x00C7,
    0x010C, 0x00C9, 0x0118, 0x00CB, 0x011A, 0x00CD, 0x00CE, 0x010E,
    0x0110, 0x0143, 0x0147, 0x00D3, 0x00D4, 0x0150, 0x00D6, 0x00D7,
    0x0158, 0x016E, 0x00DA, 0x0170, 0x00DC, 0x00DD, 0x0162, 0x00DF,
    0x0155, 0x00E1, 0x00E2, 0x0103, 0x00E4, 0x013A, 0x0107, 0x00E7,
    0x010D, 0x00E9, 0x0119, 0x00EB, 0x011B, 0x00ED, 0x00EE, 0x010F,
    0x0111, 0x0144, 0x0148, 0x00F3, 0x00F4, 0x0151, 0x00F6, 0x00F7,
    0x0159, 0x016F, 0x00FA, 0x0171, 0x00FC, 0x00FD, 0x0163, 0x02D9,
];

#[rustfmt::skip]
const ISO_8859_15_HIGH: [u16; 128] = [
    0x0080, 0x0081, 0x0082, 0x0083, 0x0084, 0x0085, 0x0086, 0x0087,
    0x0088, 0x0089, 0x008A, 0x008B, 0x008C, 0x008D, 0x008E, 0x008F,
    0x0090, 0x0091, 0x0092, 0x0093, 0x0094, 0x0095, 0x0096, 0x0097,
    0x0098, 0x0099, 0x009A, 0x009B, 0x009C, 0x009D, 0x009E, 0x009F,
    0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x20AC, 0x00A5, 0x0160, 0x00A7,
    0x0161, 0x00A9, 0x00AA, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF,
    0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x017D, 0x00B5, 0x00B6, 0x00B7,
    0x017E, 0x00B9, 0x00BA, 0x00BB, 0x0152, 0x0153, 0x0178, 0x00BF,
    0x00C0, 0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7,
    0x00C8, 0x00C9, 0x00CA, 0x00CB, 0x00CC, 0x00CD, 0x00CE, 0x00CF,
    0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6, 0x00D7,
    0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF,
    0x00E0, 0x00E1, 0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7,
    0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC, 0x00ED, 0x00EE, 0x00EF,
    0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
    0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
];

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-71 — Support 9 pure-Rust corpus character encodings without external encoding crates.
/// Character encoding supported by pure-Rust corpus decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CorpusEncoding {
    /// Strict UTF-8 (default).
    #[default]
    Utf8,
    /// Strict 7-bit US-ASCII (`0x00..=0x7F`).
    Ascii,
    /// ISO-8859-1 / Latin-1 (`0x00..=0xFF` mapped 1:1 to U+0000..=U+00FF).
    Latin1,
    /// Windows-1252 / CP1252 (rejecting undefined C1 code points).
    Windows1252,
    /// ISO-8859-2 / Latin-2 (Central European).
    Iso8859_2,
    /// ISO-8859-15 / Latin-9 (Western European with Euro sign).
    Iso8859_15,
    /// UTF-16 little-endian (with optional leading BOM stripped).
    Utf16Le,
    /// UTF-16 big-endian (with optional leading BOM stripped).
    Utf16Be,
    /// EUC-JP (ASCII + JIS X 0208 2-byte plane + SS2 half-width katakana).
    EucJp,
}

impl CorpusEncoding {
    /// Canonical lowercase name of this encoding.
    pub fn name(self) -> &'static str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Ascii => "ascii",
            Self::Latin1 => "latin-1",
            Self::Windows1252 => "windows-1252",
            Self::Iso8859_2 => "iso-8859-2",
            Self::Iso8859_15 => "iso-8859-15",
            Self::Utf16Le => "utf-16-le",
            Self::Utf16Be => "utf-16-be",
            Self::EucJp => "euc-jp",
        }
    }

    /// Parse a standard encoding alias (case-insensitive) into [`CorpusEncoding`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_name(label: &str) -> Result<Self> {
        let norm: String = label
            .trim()
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match norm.as_str() {
            "utf8" | "utf8sig" => Ok(Self::Utf8),
            "ascii" | "usascii" => Ok(Self::Ascii),
            "latin1" | "iso88591" | "l1" => Ok(Self::Latin1),
            "windows1252" | "cp1252" => Ok(Self::Windows1252),
            "iso88592" | "latin2" | "l2" => Ok(Self::Iso8859_2),
            "iso885915" | "latin9" | "l9" => Ok(Self::Iso8859_15),
            "utf16le" => Ok(Self::Utf16Le),
            "utf16be" => Ok(Self::Utf16Be),
            "eucjp" => Ok(Self::EucJp),
            _ => Err(NltkError::invalid_argument(
                "encoding",
                format!("unsupported corpus encoding `{label}`"),
            )),
        }
    }

    // DD:DQ-71 — Decode raw bytes strictly in safe Rust without external crates.
    // DD:DQ-73 — Map character decoding failures to NltkError::Serialization.
    /// Strictly decode `bytes` into a Rust `String` using this encoding.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] when malformed encoded or textual formats occur.
    pub fn decode_bytes(self, bytes: &[u8]) -> Result<String> {
        match self {
            Self::Utf8 => std::str::from_utf8(bytes)
                .map(ToOwned::to_owned)
                .map_err(|err| {
                    NltkError::serialization("utf-8", format!("invalid UTF-8 byte sequence: {err}"))
                }),
            Self::Ascii => {
                if let Some((idx, byte)) = bytes.iter().enumerate().find(|(_, b)| **b >= 0x80) {
                    return Err(NltkError::serialization(
                        "ascii",
                        format!("non-ASCII byte 0x{byte:02X} at offset {idx}"),
                    ));
                }
                std::str::from_utf8(bytes)
                    .map(ToOwned::to_owned)
                    .map_err(|err| {
                        NltkError::serialization(
                            "ascii",
                            format!("invalid ASCII byte sequence: {err}"),
                        )
                    })
            }
            Self::Latin1 => {
                let mut out = String::with_capacity(bytes.len());
                for &b in bytes {
                    out.push(char::from(b));
                }
                Ok(out)
            }
            Self::Windows1252 => {
                decode_single_byte_table(bytes, &WINDOWS_1252_HIGH, "windows-1252")
            }
            Self::Iso8859_2 => decode_single_byte_table(bytes, &ISO_8859_2_HIGH, "iso-8859-2"),
            Self::Iso8859_15 => decode_single_byte_table(bytes, &ISO_8859_15_HIGH, "iso-8859-15"),
            Self::Utf16Le => decode_utf16(bytes, true),
            Self::Utf16Be => decode_utf16(bytes, false),
            Self::EucJp => decode_euc_jp(bytes),
        }
    }
}

fn decode_single_byte_table(bytes: &[u8], table: &[u16; 128], fmt: &str) -> Result<String> {
    let mut out = String::with_capacity(bytes.len());
    for (idx, &b) in bytes.iter().enumerate() {
        if b < 0x80 {
            out.push(char::from(b));
        } else {
            let cp = table[(b - 0x80) as usize];
            if cp == 0 {
                return Err(NltkError::serialization(
                    fmt,
                    format!("undefined {fmt} byte 0x{b:02X} at offset {idx}"),
                ));
            }
            let ch = char::from_u32(u32::from(cp)).ok_or_else(|| {
                NltkError::serialization(
                    fmt,
                    format!("invalid Unicode code point U+{cp:04X} for {fmt}"),
                )
            })?;
            out.push(ch);
        }
    }
    Ok(out)
}

fn decode_utf16(bytes: &[u8], little_endian: bool) -> Result<String> {
    let fmt = if little_endian {
        "utf-16-le"
    } else {
        "utf-16-be"
    };
    if !bytes.len().is_multiple_of(2) {
        return Err(NltkError::serialization(
            fmt,
            format!("odd byte count {} for {fmt}", bytes.len()),
        ));
    }
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let unit = if little_endian {
            u16::from_le_bytes([chunk[0], chunk[1]])
        } else {
            u16::from_be_bytes([chunk[0], chunk[1]])
        };
        units.push(unit);
    }
    let slice = if units.first() == Some(&0xFEFF) {
        &units[1..]
    } else {
        &units[..]
    };

    let mut out = String::with_capacity(slice.len());
    for (idx, decoded) in char::decode_utf16(slice.iter().copied()).enumerate() {
        match decoded {
            Ok(ch) => out.push(ch),
            Err(err) => {
                return Err(NltkError::serialization(
                    fmt,
                    format!("invalid {fmt} surrogate at code unit {idx}: {err}"),
                ));
            }
        }
    }
    Ok(out)
}

fn decode_euc_jp(bytes: &[u8]) -> Result<String> {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b1 = bytes[i];
        if b1 < 0x80 {
            out.push(char::from(b1));
            i += 1;
        } else if b1 == 0x8E {
            // SS2: JIS X 0201 half-width katakana (0xA1..=0xDF -> U+FF61..=U+FF9F).
            if i + 1 >= bytes.len() {
                return Err(NltkError::serialization(
                    "euc-jp",
                    format!("truncated EUC-JP SS2 sequence at offset {i}"),
                ));
            }
            let b2 = bytes[i + 1];
            if !(0xA1..=0xDF).contains(&b2) {
                return Err(NltkError::serialization(
                    "euc-jp",
                    format!("invalid EUC-JP SS2 trailing byte 0x{b2:02X} at offset {i}"),
                ));
            }
            let cp = 0xFF61u32 + u32::from(b2 - 0xA1);
            let ch = char::from_u32(cp).ok_or_else(|| {
                NltkError::serialization("euc-jp", format!("invalid katakana scalar U+{cp:04X}"))
            })?;
            out.push(ch);
            i += 2;
        } else if b1 == 0x8F {
            return Err(NltkError::serialization(
                "euc-jp",
                format!("unsupported EUC-JP SS3 (JIS X 0212) sequence at offset {i}"),
            ));
        } else if (0xA1..=0xFE).contains(&b1) {
            if i + 1 >= bytes.len() {
                return Err(NltkError::serialization(
                    "euc-jp",
                    format!("truncated EUC-JP 2-byte sequence at offset {i}"),
                ));
            }
            let b2 = bytes[i + 1];
            if !(0xA1..=0xFE).contains(&b2) {
                return Err(NltkError::serialization(
                    "euc-jp",
                    format!(
                        "invalid EUC-JP trailing byte 0x{b2:02X} after 0x{b1:02X} at offset {i}"
                    ),
                ));
            }
            let idx = usize::from(b1 - 0xA1) * 94 + usize::from(b2 - 0xA1);
            let cp = JIS0208_TO_UCS2[idx];
            if cp == 0 {
                return Err(NltkError::serialization(
                    "euc-jp",
                    format!("unmapped JIS X 0208 pair 0x{b1:02X} 0x{b2:02X} at offset {i}"),
                ));
            }
            let ch = char::from_u32(u32::from(cp)).ok_or_else(|| {
                NltkError::serialization(
                    "euc-jp",
                    format!("invalid Unicode scalar U+{cp:04X} for EUC-JP"),
                )
            })?;
            out.push(ch);
            i += 2;
        } else {
            return Err(NltkError::serialization(
                "euc-jp",
                format!("invalid EUC-JP lead byte 0x{b1:02X} at offset {i}"),
            ));
        }
    }
    Ok(out)
}

// DD:DQ-74 — Support global single encoding or per-file / BoundedRegex pattern-mapped encodings.
/// Encoding assignment strategy across the files of a corpus.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum EncodingSpec {
    /// Use a single encoding for every file in the corpus.
    Single(CorpusEncoding),
    /// Map individual file IDs to specific encodings with a fallback default.
    ByFileId {
        /// Deterministic map from normalized file ID to encoding.
        map: BTreeMap<String, CorpusEncoding>,
        /// Fallback encoding for file IDs not listed in `map`.
        default: CorpusEncoding,
    },
    /// Match file IDs against ordered `(pattern, encoding)` rules with a fallback default.
    ByPattern {
        /// Ordered list of bounded regex rules tested against each file ID.
        rules: Vec<(BoundedRegex, CorpusEncoding)>,
        /// Fallback encoding when no pattern matches.
        default: CorpusEncoding,
    },
}

impl Default for EncodingSpec {
    fn default() -> Self {
        Self::Single(CorpusEncoding::Utf8)
    }
}

impl From<CorpusEncoding> for EncodingSpec {
    fn from(encoding: CorpusEncoding) -> Self {
        Self::Single(encoding)
    }
}

impl EncodingSpec {
    /// Construct a pattern-based [`EncodingSpec`] compiled through [`BoundedRegex`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn from_patterns(
        patterns: &[(&str, CorpusEncoding)],
        default: CorpusEncoding,
        limits: &RedosLimits,
    ) -> Result<Self> {
        let mut rules = Vec::with_capacity(patterns.len());
        for &(pat, enc) in patterns {
            let compiled = BoundedRegex::new(pat, *limits)?;
            rules.push((compiled, enc));
        }
        Ok(Self::ByPattern { rules, default })
    }

    /// Resolve the [`CorpusEncoding`] assigned to `fileid`.
    pub fn resolve(&self, fileid: &str) -> CorpusEncoding {
        match self {
            Self::Single(enc) => *enc,
            Self::ByFileId { map, default } => map.get(fileid).copied().unwrap_or(*default),
            Self::ByPattern { rules, default } => {
                for (rx, enc) in rules {
                    if let Ok(true) = rx.is_match(fileid) {
                        return *enc;
                    }
                }
                *default
            }
        }
    }
}
