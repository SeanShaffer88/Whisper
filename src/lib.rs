//! Whisper — pure logic core: error convention, JSON, transcript model.
//! The audio pipeline lives in [`audio`], the whisper.cpp engine in
//! [`engine`], and the C ABI in [`ffi`].
//!
//! Design: load a ggml Whisper model once into a context handle, then
//! transcribe WAV files or raw PCM buffers with it. Transcription is
//! fully offline — the model file is the only input besides the audio.
//! Nothing is uploaded anywhere.
//!
//! The engine (whisper.cpp) is a vendored component: pinned in
//! pins.txt, fetched + hash-verified by fetch scripts, never committed.
//! When it is absent at build time the crate still compiles and its
//! engine entry points report [`ERR_NOT_SUPPORTED`].

pub mod audio;
pub mod engine;
pub mod ffi;

pub const VERSION: &str = "0.2.0";
pub const VERSION_MAJOR: u32 = 0;
pub const VERSION_MINOR: u32 = 2;
pub const VERSION_PATCH: u32 = 0;

pub const WS_OK: i32 = 0;
pub const ERR_INVALID_ARG: i32 = 1;
pub const ERR_NOT_SUPPORTED: i32 = 2;
pub const ERR_NOT_FOUND: i32 = 3;
pub const ERR_ACCESS_DENIED: i32 = 4;
pub const ERR_PLATFORM: i32 = 5;
pub const ERR_INTERNAL: i32 = 6;

pub type CResult<T> = Result<T, (i32, String)>;

/// `ws_transcribe_wav` flag: translate the audio to English.
pub const FLAG_TRANSLATE: u32 = 1 << 0;
/// `ws_transcribe_wav` flag: omit the per-segment list from the JSON.
pub const FLAG_NO_SEGMENTS: u32 = 1 << 1;
/// `ws_transcribe_*` flag: attach a `words` array (word-level times) to
/// each segment. Word times only appear when this flag is set; without
/// it the JSON schema is the v0.1 shape exactly.
pub const FLAG_WORD_TIMES: u32 = 1 << 2;

/// One word with word-level timestamps (milliseconds from the audio
/// start), grouped from whisper's token timestamps on whitespace
/// boundaries. Only emitted when `FLAG_WORD_TIMES` is requested.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub word: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// One transcript segment (times in milliseconds from the audio start).
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    /// Word-level times; `None` unless `FLAG_WORD_TIMES` was requested.
    pub words: Option<Vec<Word>>,
}

/// A completed transcription.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    /// Concatenation of the segment texts, trimmed.
    pub text: String,
    /// Detected (or requested) language code, e.g. "en".
    pub language: String,
    /// Duration of the transcribed audio.
    pub duration_ms: u64,
    pub segments: Vec<Segment>,
}

/// Render a transcript in the JSON shape `ws_transcribe_wav` returns:
/// `{"text": ..., "language": ..., "duration_ms": ..., "segments": [...]}`
/// with the `segments` key omitted entirely when `include_segments` is
/// false (the FLAG_NO_SEGMENTS behavior). Segments that carry word
/// times (FLAG_WORD_TIMES) gain a `"words"` array inside themselves;
/// word times never appear without segments.
pub fn transcript_json(t: &Transcript, include_segments: bool) -> String {
    let mut out = String::with_capacity(t.text.len() + 128);
    out.push_str("{\"text\": \"");
    out.push_str(&json_escape(&t.text));
    out.push_str("\", \"language\": \"");
    out.push_str(&json_escape(&t.language));
    out.push_str("\", \"duration_ms\": ");
    out.push_str(&t.duration_ms.to_string());
    if include_segments {
        out.push_str(", \"segments\": [");
        for (i, s) in t.segments.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str("{\"start_ms\": ");
            out.push_str(&s.start_ms.to_string());
            out.push_str(", \"end_ms\": ");
            out.push_str(&s.end_ms.to_string());
            out.push_str(", \"text\": \"");
            out.push_str(&json_escape(&s.text));
            out.push('"');
            if let Some(words) = &s.words {
                out.push_str(", \"words\": [");
                for (j, w) in words.iter().enumerate() {
                    if j > 0 {
                        out.push_str(", ");
                    }
                    out.push_str("{\"word\": \"");
                    out.push_str(&json_escape(&w.word));
                    out.push_str("\", \"start_ms\": ");
                    out.push_str(&w.start_ms.to_string());
                    out.push_str(", \"end_ms\": ");
                    out.push_str(&w.end_ms.to_string());
                    out.push('}');
                }
                out.push(']');
            }
            out.push('}');
        }
        out.push(']');
    }
    out.push('}');
    out
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod c_header {
    /// Parse the numeric value of a simple C `#define` from a header
    /// — supports plain integers with `u`/`ll` suffixes and one `<<`
    /// shift (e.g. `(1u << 2)`), comments stripped. Used to keep
    /// `include/whisper.h` in lockstep with the Rust constants.
    pub fn define_value(header: &str, name: &str) -> Option<u64> {
        let prefix = format!("#define {name} ");
        let line = header
            .lines()
            .map(|l| l.trim())
            .find(|l| l.starts_with(&prefix))?;
        let expr = line.strip_prefix(&prefix)?.split("/*").next()?.trim();
        let clean = |t: &str| -> Option<u64> {
            let t = t.trim().trim_matches(['(', ')']);
            let t = t.trim_end_matches(['u', 'U', 'l', 'L']);
            t.parse().ok()
        };
        if let Some((a, b)) = expr.split_once("<<") {
            let shift = clean(b)?;
            return Some(clean(a)? << u32::try_from(shift).ok()?);
        }
        clean(expr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Transcript {
        Transcript {
            text: "Ask not what your country can do for you.".into(),
            language: "en".into(),
            duration_ms: 11_000,
            segments: vec![
                Segment {
                    start_ms: 0,
                    end_ms: 5_400,
                    text: " Ask not what your country".into(),
                    words: None,
                },
                Segment {
                    start_ms: 5_400,
                    end_ms: 11_000,
                    text: " can do for you.".into(),
                    words: None,
                },
            ],
        }
    }

    #[test]
    fn json_shape_with_segments() {
        let j = transcript_json(&sample(), true);
        assert_eq!(
            j,
            "{\"text\": \"Ask not what your country can do for you.\", \
             \"language\": \"en\", \"duration_ms\": 11000, \"segments\": [\
             {\"start_ms\": 0, \"end_ms\": 5400, \"text\": \" Ask not what your country\"}, \
             {\"start_ms\": 5400, \"end_ms\": 11000, \"text\": \" can do for you.\"}]}"
        );
    }

    #[test]
    fn json_shape_without_segments_omits_key() {
        let j = transcript_json(&sample(), false);
        assert!(!j.contains("segments"), "{j}");
        assert!(j.contains("\"duration_ms\": 11000"), "{j}");
    }

    #[test]
    fn json_escapes_quotes_backslash_and_controls() {
        let mut t = sample();
        t.text = "say \"hi\" \\ \u{1}\n".into();
        let j = transcript_json(&t, false);
        assert!(j.contains("say \\\"hi\\\" \\\\ \\u0001\\n"), "{j}");
    }

    #[test]
    fn json_empty_segments_is_empty_array() {
        let mut t = sample();
        t.segments.clear();
        let j = transcript_json(&t, true);
        assert!(j.contains("\"segments\": []"), "{j}");
    }

    #[test]
    fn json_word_times_only_when_present() {
        let mut t = sample();
        t.segments[0].words = Some(vec![Word {
            word: "Ask".into(),
            start_ms: 120,
            end_ms: 460,
        }]);
        let j = transcript_json(&t, true);
        assert!(
            j.contains(
                "{\"start_ms\": 0, \"end_ms\": 5400, \"text\": \" Ask not what your country\", \
                 \"words\": [{\"word\": \"Ask\", \"start_ms\": 120, \"end_ms\": 460}]}"
            ),
            "{j}"
        );
        // Second segment has no words: no stray "words" key for it.
        assert_eq!(j.matches("\"words\"").count(), 1, "{j}");
        // Words never appear when segments are omitted.
        let j2 = transcript_json(&t, false);
        assert!(!j2.contains("words"), "{j2}");
    }
}
