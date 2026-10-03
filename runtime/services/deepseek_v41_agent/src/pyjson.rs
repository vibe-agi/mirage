//! Python `json` semantics for the DeepSeek-V4.1 prompt encoder.
//!
//! The official `encoding.py` parses tool-call arguments with `json.loads` and
//! writes tool schemas, argument values and response formats with
//! `json.dumps(value, ensure_ascii=False)`. Both differ from `serde_json` in
//! ways that reach the prompt text:
//! - integers are unbounded and `-0` is the integer `0`;
//! - floats print as Python's `repr`: `1e+16`, `1e-05`, `100000.0`;
//! - `NaN`, `Infinity` and `-Infinity` are accepted and printed as such;
//! - a duplicate object key keeps its first position and its last value.
//!
//! [`loads`] and [`dumps`] reproduce that behaviour (strict mode, the
//! default). Values that arrive as `serde_json::Value` (tool schemas parsed by
//! the request deserializer) convert exactly unless `serde_json` already lost
//! information: an integer beyond 64 bits or a `-0` literal became a float.
//! A lone UTF-16 surrogate escape, which a Python `str` can hold, is a parse
//! error here.

use serde_json::Value;

/// A Python value produced by `json.loads`.
#[derive(Clone, Debug, PartialEq)]
pub enum PyValue {
    Null,
    Bool(bool),
    /// A Python `int` as its canonical decimal digits (`-` only when negative).
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<PyValue>),
    /// A `dict` in insertion order.
    Dict(Vec<(String, PyValue)>),
}

impl PyValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            _ => None,
        }
    }

    pub fn from_json(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(flag) => Self::Bool(*flag),
            Value::Number(number) => {
                if let Some(unsigned) = number.as_u64() {
                    Self::Int(unsigned.to_string())
                } else if let Some(signed) = number.as_i64() {
                    Self::Int(signed.to_string())
                } else {
                    Self::Float(number.as_f64().unwrap_or(f64::NAN))
                }
            }
            Value::String(text) => Self::Str(text.clone()),
            Value::Array(items) => Self::List(items.iter().map(Self::from_json).collect()),
            Value::Object(map) => Self::Dict(
                map.iter()
                    .map(|(key, value)| (key.clone(), Self::from_json(value)))
                    .collect(),
            ),
        }
    }
}

/// Nesting limit (Python's is its recursion limit, about 1000 frames minus
/// the caller's depth; arguments this deep do not occur).
const MAX_DEPTH: usize = 512;

struct Parser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn skip_whitespace(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.at) {
            self.at += 1;
        }
    }

    fn error(&self, what: &str) -> String {
        format!("{what} at byte {}", self.at)
    }

    fn literal(&mut self, word: &str) -> bool {
        if self.text[self.at..].starts_with(word) {
            self.at += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<PyValue, String> {
        if depth > MAX_DEPTH {
            return Err(self.error("maximum nesting depth exceeded"));
        }
        match self.bytes.get(self.at) {
            Some(b'"') => {
                self.at += 1;
                self.string().map(PyValue::Str)
            }
            Some(b'{') => {
                self.at += 1;
                self.object(depth)
            }
            Some(b'[') => {
                self.at += 1;
                self.array(depth)
            }
            Some(b'n') if self.literal("null") => Ok(PyValue::Null),
            Some(b't') if self.literal("true") => Ok(PyValue::Bool(true)),
            Some(b'f') if self.literal("false") => Ok(PyValue::Bool(false)),
            Some(b'N') if self.literal("NaN") => Ok(PyValue::Float(f64::NAN)),
            Some(b'I') if self.literal("Infinity") => Ok(PyValue::Float(f64::INFINITY)),
            Some(b'-') if self.text[self.at..].starts_with("-Infinity") => {
                self.at += "-Infinity".len();
                Ok(PyValue::Float(f64::NEG_INFINITY))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.error("Expecting value")),
        }
    }

    /// `NUMBER_RE = (-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?`
    fn number(&mut self) -> Result<PyValue, String> {
        let start = self.at;
        let digits = |parser: &mut Self| {
            let begin = parser.at;
            while let Some(b'0'..=b'9') = parser.bytes.get(parser.at) {
                parser.at += 1;
            }
            parser.at - begin
        };
        if self.bytes.get(self.at) == Some(&b'-') {
            self.at += 1;
        }
        match self.bytes.get(self.at) {
            Some(b'0') => self.at += 1,
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => {
                self.at = start;
                return Err(self.error("Expecting value"));
            }
        }
        let integer_end = self.at;
        let mut is_float = false;
        if self.bytes.get(self.at) == Some(&b'.') {
            let dot = self.at;
            self.at += 1;
            if digits(self) == 0 {
                self.at = dot;
            } else {
                is_float = true;
            }
        }
        if let Some(b'e' | b'E') = self.bytes.get(self.at) {
            let mark = self.at;
            self.at += 1;
            if let Some(b'+' | b'-') = self.bytes.get(self.at) {
                self.at += 1;
            }
            if digits(self) == 0 {
                self.at = mark;
            } else {
                is_float = true;
            }
        }
        let text = &self.text[start..self.at];
        if is_float {
            // Python float(): correctly rounded, overflow to +-inf.
            text.parse::<f64>()
                .map(PyValue::Float)
                .map_err(|_| self.error("invalid number"))
        } else {
            let text = &self.text[start..integer_end];
            let magnitude = text.trim_start_matches('-');
            Ok(PyValue::Int(if magnitude == "0" {
                "0".to_string()
            } else {
                text.to_string()
            }))
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let hex = self
            .text
            .get(self.at..self.at + 4)
            .filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| self.error("Invalid \\uXXXX escape"))?;
        self.at += 4;
        u32::from_str_radix(hex, 16).map_err(|_| self.error("Invalid \\uXXXX escape"))
    }

    /// `py_scanstring` with `strict=True`, after the opening quote.
    fn string(&mut self) -> Result<String, String> {
        let mut out = String::new();
        loop {
            let run = self.at;
            while let Some(&byte) = self.bytes.get(self.at) {
                if byte == b'"' || byte == b'\\' || byte < 0x20 {
                    break;
                }
                self.at += 1;
            }
            out.push_str(&self.text[run..self.at]);
            match self.bytes.get(self.at) {
                None => return Err(self.error("Unterminated string")),
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    let escape = *self
                        .bytes
                        .get(self.at)
                        .ok_or_else(|| self.error("Unterminated string"))?;
                    self.at += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.hex4()?;
                            let code = if (0xd800..=0xdbff).contains(&first)
                                && self.text[self.at..].starts_with("\\u")
                            {
                                let mark = self.at;
                                self.at += 2;
                                let second = self.hex4()?;
                                if (0xdc00..=0xdfff).contains(&second) {
                                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                                } else {
                                    self.at = mark;
                                    first
                                }
                            } else {
                                first
                            };
                            out.push(char::from_u32(code).ok_or_else(|| {
                                self.error("lone surrogate escapes are not representable")
                            })?);
                        }
                        _ => return Err(self.error("Invalid \\escape")),
                    }
                }
                Some(_) => return Err(self.error("Invalid control character")),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<PyValue, String> {
        let mut entries: Vec<(String, PyValue)> = Vec::new();
        self.skip_whitespace();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(PyValue::Dict(entries));
        }
        loop {
            if self.bytes.get(self.at) != Some(&b'"') {
                return Err(self.error("Expecting property name enclosed in double quotes"));
            }
            self.at += 1;
            let key = self.string()?;
            self.skip_whitespace();
            if self.bytes.get(self.at) != Some(&b':') {
                return Err(self.error("Expecting ':' delimiter"));
            }
            self.at += 1;
            self.skip_whitespace();
            let value = self.value(depth + 1)?;
            match entries.iter_mut().find(|(existing, _)| *existing == key) {
                Some(entry) => entry.1 = value,
                None => entries.push((key, value)),
            }
            self.skip_whitespace();
            match self.bytes.get(self.at) {
                Some(b'}') => {
                    self.at += 1;
                    return Ok(PyValue::Dict(entries));
                }
                Some(b',') => {
                    self.at += 1;
                    self.skip_whitespace();
                }
                _ => return Err(self.error("Expecting ',' delimiter")),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<PyValue, String> {
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.bytes.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok(PyValue::List(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.skip_whitespace();
            match self.bytes.get(self.at) {
                Some(b']') => {
                    self.at += 1;
                    return Ok(PyValue::List(items));
                }
                Some(b',') => {
                    self.at += 1;
                    self.skip_whitespace();
                }
                _ => return Err(self.error("Expecting ',' delimiter")),
            }
        }
    }
}

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<PyValue, String> {
    let mut parser = Parser {
        text,
        bytes: text.as_bytes(),
        at: 0,
    };
    parser.skip_whitespace();
    let value = parser.value(0)?;
    parser.skip_whitespace();
    if parser.at != text.len() {
        return Err(parser.error("Extra data"));
    }
    Ok(value)
}

/// `float.__repr__` (shortest round-trip digits; exponent form when the
/// decimal exponent is below -4 or at least 16), with `json`'s spellings of
/// the non-finite values.
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // Rust's shortest representation, as d[.ddd]e<exp>.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("LowerExp always has an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    // value = 0.DIGITS x 10^point
    let point = exponent + 1;
    let body = if point <= -4 || point > 16 {
        let mut text = digits[..1].to_string();
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }
        let shown = point - 1;
        format!("{text}e{}{:02}", if shown < 0 { '-' } else { '+' }, shown.abs())
    } else if point <= 0 {
        format!("0.{}{digits}", "0".repeat((-point) as usize))
    } else if point as usize >= digits.len() {
        format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
    } else {
        let point = point as usize;
        format!("{}.{}", &digits[..point], &digits[point..])
    };
    if value < 0.0 { format!("-{body}") } else { body }
}

/// `encode_basestring` (`ensure_ascii=False`): quotes and escapes `"`, `\`,
/// and the control characters U+0000..U+001F.
pub fn quote(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
}

fn write(value: &PyValue, out: &mut String) {
    match value {
        PyValue::Null => out.push_str("null"),
        PyValue::Bool(true) => out.push_str("true"),
        PyValue::Bool(false) => out.push_str("false"),
        PyValue::Int(digits) => out.push_str(digits),
        PyValue::Float(number) => out.push_str(&float_repr(*number)),
        PyValue::Str(text) => quote(text, out),
        PyValue::List(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write(item, out);
            }
            out.push(']');
        }
        PyValue::Dict(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                quote(key, out);
                out.push_str(": ");
                write(item, out);
            }
            out.push('}');
        }
    }
}

/// `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(value: &PyValue) -> String {
    let mut out = String::new();
    write(value, &mut out);
    out
}

/// [`dumps`] of a `serde_json` value.
pub fn dumps_json(value: &Value) -> String {
    dumps(&PyValue::from_json(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_python_repr() {
        for (value, repr) in [
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (9999999999999998.0, "9999999999999998.0"),
            (1e-5, "1e-05"),
            (1.25e-5, "1.25e-05"),
            (0.0001, "0.0001"),
            (0.1, "0.1"),
            (100000.0, "100000.0"),
            (30.5, "30.5"),
            (1.0, "1.0"),
            (-2.5, "-2.5"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1e100, "1e+100"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (123456789012345678.0, "1.2345678901234568e+17"),
            (f64::NAN, "NaN"),
            (f64::NEG_INFINITY, "-Infinity"),
        ] {
            assert_eq!(float_repr(value), repr, "{value:e}");
        }
    }

    #[test]
    fn loads_follows_python_number_and_key_rules() {
        let parsed = loads(r#" {"a": -0, "b": 1e2, "c": 123456789012345678901234567890, "a": [NaN, -Infinity, 1.0E+2], "d": "\ud83d\ude00\u00e9\n"} "#).unwrap();
        assert_eq!(
            dumps(&parsed),
            r#"{"a": [NaN, -Infinity, 100.0], "b": 100.0, "c": 123456789012345678901234567890, "d": "😀é\n"}"#
        );
        for bad in ["", "[1,]", "{\"a\" 1}", "01", "[01]", "\"\t\"", "\"\\x\"", "1 2", "-", "tru"] {
            assert!(loads(bad).is_err(), "{bad}");
        }
        assert_eq!(dumps(&loads("\"\\u001f\\u007f\"").unwrap()), "\"\\u001f\u{7f}\"");
    }

    #[test]
    fn serde_values_convert_in_order() {
        let value: Value = serde_json::from_str(r#"{"z": 1, "a": {"y": [true, null, 2.50]}, "m": -7}"#).unwrap();
        assert_eq!(dumps_json(&value), r#"{"z": 1, "a": {"y": [true, null, 2.5]}, "m": -7}"#);
    }
}
