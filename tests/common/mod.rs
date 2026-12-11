//! Shared helpers for the integration tests: a small structural JSON
//! parser (zero dependencies — the house rule) plus env-gated fixture
//! access. Every transcript assertion in this suite goes through the
//! parser, so "it contains a substring" never passes for malformed
//! output.

#![allow(dead_code)]

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().and_then(|n| {
            if n >= 0.0 && n.fract() == 0.0 && n <= u64::MAX as f64 {
                Some(n as u64)
            } else {
                None
            }
        })
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
    /// Key/value pairs of an object, in document order.
    pub fn keys(&self) -> Vec<&str> {
        match self {
            Json::Obj(fields) => fields.iter().map(|(k, _)| k.as_str()).collect(),
            _ => Vec::new(),
        }
    }
}

/// Parse a complete JSON document; rejects trailing garbage, bad
/// escapes, control characters in strings, and depth > 64.
pub fn parse(s: &str) -> Result<Json, String> {
    let b = s.as_bytes();
    let mut p = Parser { b, i: 0 };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != b.len() {
        return Err(format!("trailing data at byte {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Result<u8, String> {
        self.b
            .get(self.i)
            .copied()
            .ok_or_else(|| "unexpected end of input".to_string())
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek()? == c {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, self.i))
        }
    }
    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 64 {
            return Err("nesting too deep".into());
        }
        match self.peek()? {
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => self.literal("true", Json::Bool(true)),
            b'f' => self.literal("false", Json::Bool(false)),
            b'n' => self.literal("null", Json::Null),
            _ => self.number(),
        }
    }
    fn literal(&mut self, word: &str, v: Json) -> Result<Json, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(format!("invalid literal at byte {}", self.i))
        }
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.i < self.b.len() && self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len()
            && matches!(
                self.b[self.i],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i])
            .ok()
            .and_then(|t| t.parse::<f64>().ok())
            .map(Json::Num)
            .ok_or_else(|| format!("invalid number at byte {start}"))
    }
    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let c = self.peek()?;
            match c {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 1;
                    let e = self.peek()?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            if self.i + 4 > self.b.len() {
                                return Err("truncated \\u escape".into());
                            }
                            let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                                .map_err(|_| "bad \\u escape".to_string())?;
                            let cp = u32::from_str_radix(hex, 16)
                                .map_err(|_| "bad \\u escape".to_string())?;
                            self.i += 4;
                            // Lone surrogates are rejected: a valid
                            // transcript must be valid Unicode.
                            out.push(
                                char::from_u32(cp)
                                    .ok_or_else(|| format!("invalid code point {cp}"))?,
                            );
                        }
                        _ => return Err(format!("bad escape at byte {}", self.i)),
                    }
                }
                c if c < 0x20 => {
                    return Err(format!(
                        "raw control character in string at byte {}",
                        self.i
                    ))
                }
                _ => {
                    // Copy one UTF-8 scalar.
                    let rest = &self.b[self.i..];
                    let len = utf8_len(rest[0]);
                    let s = std::str::from_utf8(&rest[..len])
                        .map_err(|_| format!("invalid UTF-8 at byte {}", self.i))?;
                    out.push_str(s);
                    self.i += len;
                }
            }
        }
    }
    fn object(&mut self, depth: usize) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut fields = Vec::new();
        self.ws();
        if self.peek()? == b'}' {
            self.i += 1;
            return Ok(Json::Obj(fields));
        }
        loop {
            self.ws();
            if self.peek()? != b'"' {
                return Err(format!("expected object key at byte {}", self.i));
            }
            let k = self.string()?;
            self.ws();
            self.expect(b':')?;
            self.ws();
            let v = self.value(depth + 1)?;
            fields.push((k, v));
            self.ws();
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Ok(Json::Obj(fields));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
            }
        }
    }
    fn array(&mut self, depth: usize) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek()? == b']' {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            self.ws();
            items.push(self.value(depth + 1)?);
            self.ws();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
            }
        }
    }
}

fn utf8_len(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

/// The exact top-level key set of a full transcript (v0.1 schema).
pub fn assert_transcript_shape(v: &Json) {
    let keys = v.keys();
    assert_eq!(
        keys,
        vec!["text", "language", "duration_ms", "segments"],
        "unexpected top-level keys: {keys:?}"
    );
    assert!(
        v.get("text").unwrap().as_str().is_some(),
        "text must be a string"
    );
    assert!(
        v.get("language").unwrap().as_str().is_some(),
        "language must be a string"
    );
    let dur = v
        .get("duration_ms")
        .unwrap()
        .as_u64()
        .expect("duration_ms u64");
    let _ = dur;
    let segs = v
        .get("segments")
        .unwrap()
        .as_arr()
        .expect("segments must be an array");
    for (i, s) in segs.iter().enumerate() {
        let keys = s.keys();
        assert!(
            keys == vec!["start_ms", "end_ms", "text"]
                || keys == vec!["start_ms", "end_ms", "text", "words"],
            "segment {i} has unexpected keys: {keys:?}"
        );
        let start = s.get("start_ms").unwrap().as_u64().expect("start_ms");
        let end = s.get("end_ms").unwrap().as_u64().expect("end_ms");
        assert!(start <= end, "segment {i}: {start} > {end}");
        assert!(s.get("text").unwrap().as_str().is_some());
        if let Some(words) = s.get("words") {
            let words = words.as_arr().expect("words must be an array");
            let mut prev_start = 0u64;
            for (j, w) in words.iter().enumerate() {
                assert_eq!(
                    w.keys(),
                    vec!["word", "start_ms", "end_ms"],
                    "word {j} keys"
                );
                assert!(!w.get("word").unwrap().as_str().unwrap().is_empty());
                let ws = w.get("start_ms").unwrap().as_u64().unwrap();
                let we = w.get("end_ms").unwrap().as_u64().unwrap();
                assert!(ws <= we, "word {j}: {ws} > {we}");
                assert!(ws >= start && we <= end, "word {j} outside segment");
                assert!(ws >= prev_start, "word {j} starts before previous");
                prev_start = ws;
            }
        }
    }
}

/// Strip every whitespace character — used to compare word-grouped
/// text against segment text regardless of spacing rules.
pub fn strip_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Locate the integration fixtures (WS_MODEL / WS_SAMPLE); panics with
/// instructions when they are missing.
pub fn fixture(name: &str) -> String {
    let v = std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} must be set (run fetch.sh --source --model first)"));
    assert!(
        std::path::Path::new(&v).is_file(),
        "{name}={v} is not a file"
    );
    v
}

pub fn e2e_enabled() -> bool {
    std::env::var("WS_E2E").as_deref() == Ok("1")
}
