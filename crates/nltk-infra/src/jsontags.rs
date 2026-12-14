//! Whitelist-based tagged JSON serialization isolated from external serde types.
//!
//! Replaces Python `nltk.jsontags`'s global mutable tag dictionary with an injected,
//! thread-safe [`JsonTagRegistry`] and workspace-owned [`JsonValue`] tree backed by `BTreeMap`
//! for deterministic key ordering under nesting depth bounds ([`DEFAULT_MAX_JSON_DEPTH`]).
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::jsontags::{DEFAULT_MAX_JSON_DEPTH, JsonValue, parse_json_str};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let value = parse_json_str(r#"{"b": 2, "a": 1}"#, DEFAULT_MAX_JSON_DEPTH)?;
//! match value {
//!     JsonValue::Object(map) => {
//!         let keys: Vec<&str> = map.keys().map(String::as_str).collect();
//!         assert_eq!(keys, vec!["a", "b"]);
//!     }
//!     _ => panic!("expected JSON object"),
//! }
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::error::{NltkError, Result};

// DD:DQ-17 — Bound recursive JSON nesting depth to prevent stack exhaustion.
/// Default maximum structural nesting depth accepted by [`JsonTagRegistry`].
pub const DEFAULT_MAX_JSON_DEPTH: usize = 128;

// DD:DQ-17 — Match upstream NLTK's `!` prefix convention for single-key tagged JSON objects.
/// Prefix character marking tagged JSON object keys (for example, `"!TagName"`).
pub const TAG_PREFIX: char = '!';

// DD:DQ-17 — Parse plain JSON into deterministic JsonValue under nesting depth bounds.
/// Parse a plain JSON document into [`JsonValue`] under `max_depth` without interpreting `!`-tags.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] if `input` is malformed
/// JSON, exceeds `max_depth`, or contains non-finite numbers.
pub fn parse_json_str(input: &str, max_depth: usize) -> Result<JsonValue> {
    scan_json_depth(input, max_depth)?;
    let raw: serde_json::Value = serde_json::from_str(input)
        .map_err(|err| NltkError::serialization("json", err.to_string()))?;
    from_serde_value(raw, 0, max_depth)
}

// DD:F-2 — Isolate external serde_json::Value behind a workspace-owned deterministic value type.
// DD:F-3 — Use BTreeMap for deterministic object key ordering across runs.
// DD:DQ-17 — Provide a deterministic intermediate JSON value representation.
/// Deterministic JSON value representation independent of external JSON crate types.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer number.
    Int(i64),
    /// Finite IEEE-754 floating-point number.
    Float(f64),
    /// UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Deterministically ordered JSON object keyed by string.
    Object(BTreeMap<String, JsonValue>),
}

// DD:DQ-17 — Define an object-safe, thread-safe codec trait for whitelisted JSON tags.
/// Codec handling encoding and decoding for a single whitelisted JSON tag.
pub trait JsonTagCodec: Send + Sync {
    /// Return the tag name without the leading `!` prefix.
    fn tag(&self) -> &str;

    /// Decode the inner payload associated with this tag into a [`JsonValue`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] or a domain
    /// [`NltkError`] if `payload` does not match the tag's schema.
    fn decode_value(&self, payload: &JsonValue) -> Result<JsonValue>;

    /// Encode a domain [`JsonValue`] into the inner payload stored under this tag.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] or a domain
    /// [`NltkError`] if `payload` cannot be represented by this codec.
    fn encode_value(&self, payload: &JsonValue) -> Result<JsonValue>;
}

// DD:DQ-17 — Replace NLTK's global mutable tag dictionary with an injected thread-safe registry.
// DD:rej:pickle-deserialization — Decode only explicitly registered JSON tags without arbitrary execution.
/// Caller-owned whitelist registry for encoding and decoding `!`-tagged JSON documents.
#[derive(Clone)]
pub struct JsonTagRegistry {
    codecs: BTreeMap<String, Arc<dyn JsonTagCodec>>,
    max_depth: usize,
}

impl fmt::Debug for JsonTagRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tags: Vec<&str> = self.codecs.keys().map(String::as_str).collect();
        f.debug_struct("JsonTagRegistry")
            .field("tags", &tags)
            .field("max_depth", &self.max_depth)
            .finish()
    }
}

impl Default for JsonTagRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonTagRegistry {
    /// Create an empty registry configured with [`DEFAULT_MAX_JSON_DEPTH`].
    pub fn new() -> Self {
        Self {
            codecs: BTreeMap::new(),
            max_depth: DEFAULT_MAX_JSON_DEPTH,
        }
    }

    // DD:DQ-16 — Provide builder-style configuration on registry/config structs.
    /// Override the maximum allowed JSON structural nesting depth.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Return the configured maximum JSON structural nesting depth.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    // DD:DQ-17 — Reject empty, prefixed, and duplicate tag registrations explicitly.
    /// Register a codec under its [`JsonTagCodec::tag`] identifier.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] if the tag name
    /// is empty or whitespace-only, starts with [`TAG_PREFIX`], or is already registered.
    pub fn register(&mut self, codec: Arc<dyn JsonTagCodec>) -> Result<()> {
        let tag = codec.tag();
        if tag.is_empty() || tag.trim().is_empty() {
            return Err(NltkError::invalid_argument(
                "tag",
                "JSON tag name must not be empty or whitespace-only",
            ));
        }
        if tag.starts_with(TAG_PREFIX) {
            return Err(NltkError::invalid_argument(
                "tag",
                format!("JSON tag `{tag}` must not include the leading `{TAG_PREFIX}` prefix"),
            ));
        }
        if self.codecs.contains_key(tag) {
            return Err(NltkError::invalid_argument(
                "tag",
                format!("JSON tag `{tag}` is already registered"),
            ));
        }
        self.codecs.insert(tag.to_owned(), codec);
        Ok(())
    }

    /// Return `true` if `tag` (without leading `!`) is present in this registry.
    pub fn contains_tag(&self, tag: &str) -> bool {
        self.codecs.contains_key(tag)
    }

    /// Return all registered tag names in deterministic lexicographical order.
    pub fn registered_tags(&self) -> Vec<&str> {
        self.codecs.keys().map(String::as_str).collect()
    }

    // DD:DQ-17 — Encode whitelisted values as deterministic single-key `{"!<tag>": ...}` JSON.
    /// Encode `value` with the registered codec for `tag` and wrap it as `{"!<tag>": <payload>}`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] if `tag` is not
    /// registered, if the codec fails to encode `value`, or if the resulting structure exceeds
    /// `self.max_depth()` or contains non-finite floats.
    pub fn encode_tagged(&self, tag: &str, value: &JsonValue) -> Result<String> {
        let Some(codec) = self.codecs.get(tag) else {
            return Err(NltkError::serialization(
                "jsontags",
                format!("unregistered JSON tag `{tag}`"),
            ));
        };
        let encoded_payload = codec.encode_value(value)?;
        let mut wrapper = BTreeMap::new();
        wrapper.insert(format!("{TAG_PREFIX}{tag}"), encoded_payload);
        let root = JsonValue::Object(wrapper);
        self.encode_value(&root)
    }

    /// Serialize any [`JsonValue`] deterministically after enforcing depth and finite-float bounds.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] if `value` exceeds
    /// `self.max_depth()`, contains non-finite floating-point numbers, or fails JSON encoding.
    pub fn encode_value(&self, value: &JsonValue) -> Result<String> {
        let serde_val = to_serde_value(value, 0, self.max_depth)?;
        serde_json::to_string(&serde_val)
            .map_err(|err| NltkError::serialization("jsontags", err.to_string()))
    }

    // DD:DQ-17 — Parse JSON under depth bounds and decode `!`-tagged single-key objects bottom-up.
    /// Parse a JSON string and recursively decode whitelisted `"!<tag>"` objects bottom-up.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] if `input` is invalid
    /// JSON, exceeds `self.max_depth()`, references an unregistered `"!<tag>"`, or fails codec
    /// decoding.
    pub fn decode_str(&self, input: &str) -> Result<JsonValue> {
        let parsed = parse_json_str(input, self.max_depth)?;
        self.decode_tagged_recursive(parsed, 0)
    }

    fn decode_tagged_recursive(&self, value: JsonValue, depth: usize) -> Result<JsonValue> {
        if depth > self.max_depth {
            return Err(NltkError::serialization(
                "jsontags",
                format!(
                    "JSON nesting depth exceeds maximum allowed ({})",
                    self.max_depth
                ),
            ));
        }

        match value {
            JsonValue::Array(items) => {
                let next_depth = depth + 1;
                if next_depth > self.max_depth {
                    return Err(NltkError::serialization(
                        "jsontags",
                        format!(
                            "JSON nesting depth exceeds maximum allowed ({})",
                            self.max_depth
                        ),
                    ));
                }
                let mut decoded = Vec::with_capacity(items.len());
                for item in items {
                    decoded.push(self.decode_tagged_recursive(item, next_depth)?);
                }
                Ok(JsonValue::Array(decoded))
            }
            JsonValue::Object(entries) => {
                let next_depth = depth + 1;
                if next_depth > self.max_depth {
                    return Err(NltkError::serialization(
                        "jsontags",
                        format!(
                            "JSON nesting depth exceeds maximum allowed ({})",
                            self.max_depth
                        ),
                    ));
                }
                let mut decoded_map = BTreeMap::new();
                for (k, v) in entries {
                    let decoded_v = self.decode_tagged_recursive(v, next_depth)?;
                    decoded_map.insert(k, decoded_v);
                }

                if decoded_map.len() == 1 {
                    let is_tagged = decoded_map
                        .keys()
                        .next()
                        .is_some_and(|key| key.starts_with(TAG_PREFIX));
                    if is_tagged {
                        let Some((full_key, payload)) = decoded_map.into_iter().next() else {
                            return Err(NltkError::serialization(
                                "jsontags",
                                "failed to extract tagged JSON entry",
                            ));
                        };
                        let tag_name = &full_key[TAG_PREFIX.len_utf8()..];
                        let Some(codec) = self.codecs.get(tag_name) else {
                            return Err(NltkError::serialization(
                                "jsontags",
                                format!("unknown JSON tag `{full_key}`"),
                            ));
                        };
                        let decoded = codec.decode_value(&payload)?;
                        validate_json_value(&decoded, depth, self.max_depth)?;
                        return Ok(decoded);
                    }
                }

                Ok(JsonValue::Object(decoded_map))
            }
            other => {
                validate_json_value(&other, depth, self.max_depth)?;
                Ok(other)
            }
        }
    }
}

fn scan_json_depth(input: &str, max_depth: usize) -> Result<()> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for byte in input.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }

        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return Err(NltkError::serialization(
                        "jsontags",
                        format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                    ));
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }

    Ok(())
}

fn validate_json_value(value: &JsonValue, depth: usize, max_depth: usize) -> Result<()> {
    if depth > max_depth {
        return Err(NltkError::serialization(
            "jsontags",
            format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
        ));
    }
    match value {
        JsonValue::Float(f) if !f.is_finite() => Err(NltkError::serialization(
            "jsontags",
            "non-finite floating-point value is not allowed in JSON",
        )),
        JsonValue::Array(items) => {
            let next_depth = depth + 1;
            if next_depth > max_depth {
                return Err(NltkError::serialization(
                    "jsontags",
                    format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                ));
            }
            for item in items {
                validate_json_value(item, next_depth, max_depth)?;
            }
            Ok(())
        }
        JsonValue::Object(map) => {
            let next_depth = depth + 1;
            if next_depth > max_depth {
                return Err(NltkError::serialization(
                    "jsontags",
                    format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                ));
            }
            for val in map.values() {
                validate_json_value(val, next_depth, max_depth)?;
            }
            Ok(())
        }
        JsonValue::Null
        | JsonValue::Bool(_)
        | JsonValue::Int(_)
        | JsonValue::Float(_)
        | JsonValue::String(_) => Ok(()),
    }
}

fn from_serde_value(value: serde_json::Value, depth: usize, max_depth: usize) -> Result<JsonValue> {
    if depth > max_depth {
        return Err(NltkError::serialization(
            "jsontags",
            format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
        ));
    }

    match value {
        serde_json::Value::Null => Ok(JsonValue::Null),
        serde_json::Value::Bool(b) => Ok(JsonValue::Bool(b)),
        serde_json::Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                Ok(JsonValue::Int(i))
            } else if let Some(f) = num.as_f64() {
                if !f.is_finite() {
                    return Err(NltkError::serialization(
                        "jsontags",
                        "non-finite floating-point number is not allowed in JSON",
                    ));
                }
                Ok(JsonValue::Float(f))
            } else {
                Err(NltkError::serialization(
                    "jsontags",
                    format!("unsupported JSON number `{num}`"),
                ))
            }
        }
        serde_json::Value::String(s) => Ok(JsonValue::String(s)),
        serde_json::Value::Array(items) => {
            let next_depth = depth + 1;
            if next_depth > max_depth {
                return Err(NltkError::serialization(
                    "jsontags",
                    format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(from_serde_value(item, next_depth, max_depth)?);
            }
            Ok(JsonValue::Array(out))
        }
        serde_json::Value::Object(map) => {
            let next_depth = depth + 1;
            if next_depth > max_depth {
                return Err(NltkError::serialization(
                    "jsontags",
                    format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                ));
            }
            let mut out = BTreeMap::new();
            for (k, v) in map {
                out.insert(k, from_serde_value(v, next_depth, max_depth)?);
            }
            Ok(JsonValue::Object(out))
        }
    }
}

fn to_serde_value(value: &JsonValue, depth: usize, max_depth: usize) -> Result<serde_json::Value> {
    if depth > max_depth {
        return Err(NltkError::serialization(
            "jsontags",
            format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
        ));
    }

    match value {
        JsonValue::Null => Ok(serde_json::Value::Null),
        JsonValue::Bool(b) => Ok(serde_json::Value::Bool(*b)),
        JsonValue::Int(i) => Ok(serde_json::Value::Number(serde_json::Number::from(*i))),
        JsonValue::Float(f) => {
            if !f.is_finite() {
                return Err(NltkError::serialization(
                    "jsontags",
                    "non-finite floating-point value is not allowed in JSON",
                ));
            }
            let Some(num) = serde_json::Number::from_f64(*f) else {
                return Err(NltkError::serialization(
                    "jsontags",
                    "floating-point value cannot be represented in JSON",
                ));
            };
            Ok(serde_json::Value::Number(num))
        }
        JsonValue::String(s) => Ok(serde_json::Value::String(s.clone())),
        JsonValue::Array(items) => {
            let next_depth = depth + 1;
            if next_depth > max_depth {
                return Err(NltkError::serialization(
                    "jsontags",
                    format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(to_serde_value(item, next_depth, max_depth)?);
            }
            Ok(serde_json::Value::Array(out))
        }
        JsonValue::Object(map) => {
            let next_depth = depth + 1;
            if next_depth > max_depth {
                return Err(NltkError::serialization(
                    "jsontags",
                    format!("JSON nesting depth exceeds maximum allowed ({max_depth})"),
                ));
            }
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                out.insert(k.clone(), to_serde_value(v, next_depth, max_depth)?);
            }
            Ok(serde_json::Value::Object(out))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PairCodec;

    impl JsonTagCodec for PairCodec {
        fn tag(&self) -> &str {
            "Pair"
        }

        fn decode_value(&self, payload: &JsonValue) -> Result<JsonValue> {
            match payload {
                JsonValue::Array(items) if items.len() == 2 => {
                    let mut map = BTreeMap::new();
                    map.insert("first".to_owned(), items[0].clone());
                    map.insert("second".to_owned(), items[1].clone());
                    Ok(JsonValue::Object(map))
                }
                _ => Err(NltkError::serialization(
                    "jsontags",
                    "Pair payload must be a two-element array",
                )),
            }
        }

        fn encode_value(&self, payload: &JsonValue) -> Result<JsonValue> {
            match payload {
                JsonValue::Object(map) => {
                    let first = map
                        .get("first")
                        .ok_or_else(|| NltkError::serialization("jsontags", "missing first"))?;
                    let second = map
                        .get("second")
                        .ok_or_else(|| NltkError::serialization("jsontags", "missing second"))?;
                    Ok(JsonValue::Array(vec![first.clone(), second.clone()]))
                }
                _ => Err(NltkError::serialization(
                    "jsontags",
                    "Pair encode input must be an object",
                )),
            }
        }
    }

    struct UpperCodec;

    impl JsonTagCodec for UpperCodec {
        fn tag(&self) -> &str {
            "Upper"
        }

        fn decode_value(&self, payload: &JsonValue) -> Result<JsonValue> {
            match payload {
                JsonValue::String(s) => Ok(JsonValue::String(s.to_uppercase())),
                _ => Err(NltkError::serialization(
                    "jsontags",
                    "Upper payload must be a string",
                )),
            }
        }

        fn encode_value(&self, payload: &JsonValue) -> Result<JsonValue> {
            Ok(payload.clone())
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn registry_and_values_are_send_sync() {
        assert_send_sync::<JsonTagRegistry>();
        assert_send_sync::<JsonValue>();
    }

    #[test]
    fn key_order_is_deterministic_and_whitelist_roundtrips() {
        let mut registry = JsonTagRegistry::new();
        registry.register(Arc::new(PairCodec)).unwrap();
        registry.register(Arc::new(UpperCodec)).unwrap();
        assert_eq!(registry.registered_tags(), vec!["Pair", "Upper"]);
        assert!(registry.contains_tag("Pair"));
        assert!(!registry.contains_tag("Missing"));

        let mut obj = BTreeMap::new();
        obj.insert("second".to_owned(), JsonValue::Int(2));
        obj.insert("first".to_owned(), JsonValue::String("a".to_owned()));
        let encoded = registry
            .encode_tagged("Pair", &JsonValue::Object(obj.clone()))
            .unwrap();
        assert_eq!(encoded, r#"{"!Pair":["a",2]}"#);

        let decoded = registry.decode_str(&encoded).unwrap();
        assert_eq!(decoded, JsonValue::Object(obj));

        // Bottom-up nested tag decoding: inner !Upper resolves before outer !Pair.
        let nested = registry
            .decode_str(r#"{"!Pair":[{"!Upper":"hello"},42]}"#)
            .unwrap();
        let expected = JsonValue::Object(BTreeMap::from([
            ("first".to_owned(), JsonValue::String("HELLO".to_owned())),
            ("second".to_owned(), JsonValue::Int(42)),
        ]));
        assert_eq!(nested, expected);
    }

    #[test]
    fn unregistered_tag_and_bad_registrations_are_rejected() {
        let mut registry = JsonTagRegistry::new();
        registry.register(Arc::new(UpperCodec)).unwrap();

        let dup = registry.register(Arc::new(UpperCodec)).unwrap_err();
        assert!(matches!(dup, NltkError::InvalidArgument { .. }));

        let err = registry
            .decode_str(r#"{"!Unregistered":"payload"}"#)
            .unwrap_err();
        assert!(matches!(err, NltkError::Serialization { .. }));

        let enc_err = registry
            .encode_tagged("Missing", &JsonValue::Null)
            .unwrap_err();
        assert!(matches!(enc_err, NltkError::Serialization { .. }));

        // Multi-key objects with a `!`-prefixed key are ordinary JSON objects, not tagged objects.
        let plain = registry
            .decode_str(r#"{"!NotSingle":1,"other":2}"#)
            .unwrap();
        assert!(matches!(plain, JsonValue::Object(map) if map.len() == 2));
    }

    #[test]
    fn non_finite_floats_and_excessive_depth_are_rejected() {
        let registry = JsonTagRegistry::new().with_max_depth(3);
        assert_eq!(registry.max_depth(), 3);

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = registry.encode_value(&JsonValue::Float(bad)).unwrap_err();
            assert!(matches!(err, NltkError::Serialization { .. }));
        }

        // Non-standard NaN/Infinity tokens and overflowing exponents are rejected.
        for raw in ["NaN", "Infinity", "1e400"] {
            let err = registry.decode_str(raw).unwrap_err();
            assert!(matches!(err, NltkError::Serialization { .. }));
        }

        // Depth 3 succeeds; depth 4 fails.
        assert!(registry.decode_str("[[[1]]]").is_ok());
        let deep_err = registry.decode_str("[[[[1]]]]").unwrap_err();
        assert!(matches!(deep_err, NltkError::Serialization { .. }));

        // Brackets inside string literals do not count toward structural depth.
        assert!(registry.decode_str(r#"["[[[[[[]]]]]]"]"#).is_ok());
    }
}
