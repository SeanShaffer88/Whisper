//! C ABI surface — everything declared in include/whisper.h.
//! Conventions (house standard): string inputs are const char* UTF-8;
//! `*mut c_char` results are caller-owned (free with ws_free_string);
//! failures return an ERR_* code (or null / 0) + thread-local last
//! error; nothing unwinds across the boundary.
//!
//! The `_ex` entry points take size/version-tagged option structs:
//! the first two u32 words (`struct_size`, `version`) are always read,
//! every later field is read only when it lies inside `struct_size`,
//! and fields the caller did not supply keep whisper.cpp's own
//! defaults. A version this build does not know is rejected, never
//! guessed.

// The exported functions ARE the raw-pointer C ABI declared in
// include/whisper.h; pointer validity is the documented contract there.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};

use crate::{
    audio, engine,
    engine::{ContextOptions, DecodeOptions},
    transcript_json, ERR_INTERNAL, ERR_INVALID_ARG, FLAG_NO_SEGMENTS, WS_OK,
};

thread_local! {
    static LAST_ERROR: RefCell<(i32, CString)> =
        RefCell::new((WS_OK, CString::new("").unwrap()));
}

fn set_error(code: i32, msg: &str) {
    let clean: String = msg.chars().filter(|&c| c != '\0').collect();
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = (
            code,
            CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap()),
        );
    });
}

fn clear_error() {
    set_error(WS_OK, "");
}

fn guard<T, F: FnOnce() -> T>(f: F) -> std::thread::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
}

fn input(ptr: *const c_char, what: &str) -> Option<String> {
    if ptr.is_null() {
        set_error(ERR_INVALID_ARG, &format!("{what} must not be null"));
        return None;
    }
    match unsafe { CStr::from_ptr(ptr) }.to_str() {
        Ok(s) => Some(s.to_string()),
        Err(_) => {
            set_error(ERR_INVALID_ARG, &format!("{what} is not valid UTF-8"));
            None
        }
    }
}

/// Move a Rust String across the boundary as a caller-owned C string.
fn string_out(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(c) => {
            clear_error();
            c.into_raw()
        }
        Err(_) => {
            set_error(ERR_INTERNAL, "result contained an interior NUL byte");
            std::ptr::null_mut()
        }
    }
}

fn fail<T>(r: crate::CResult<T>) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err((c, m)) => {
            set_error(c, &m);
            None
        }
    }
}

/// Mirror of `ws_transcribe_options` (include/whisper.h).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WsTranscribeOptions {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub beam_size: u32,
    pub temperature: f32,
    pub temperature_inc: f32,
    pub no_speech_thold: f32,
    pub logprob_thold: f32,
    pub entropy_thold: f32,
}

/// Mirror of `ws_context_options` (include/whisper.h).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WsContextOptions {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<WsTranscribeOptions>() == 36);
const _: () = assert!(std::mem::size_of::<WsContextOptions>() == 16);

pub const WS_TRANSCRIBE_OPTIONS_VERSION: u32 = 1;
pub const WS_CONTEXT_OPTIONS_VERSION: u32 = 1;
const OPTS_HEADER_BYTES: u32 = 8; // struct_size + version
const OPTS_V1_BYTES: u32 = 36;
const CTX_OPTS_V1_BYTES: u32 = 16;
/// Context flags (WS_CTX_FLAG_*).
pub const CTX_FLAG_DTW: u32 = 1 << 0;

/// Parse a size/version-tagged `ws_transcribe_options`. `Ok(None)` for
/// NULL (= library defaults). Field i is read only when it lies inside
/// `struct_size`; missing fields keep whisper's defaults (None).
fn parse_decode_opts(p: *const WsTranscribeOptions) -> crate::CResult<Option<DecodeOptions>> {
    if p.is_null() {
        return Ok(None);
    }
    unsafe {
        let size = std::ptr::read(p as *const u32);
        let version = std::ptr::read((p as *const u32).add(1));
        if version != WS_TRANSCRIBE_OPTIONS_VERSION {
            return Err((
                ERR_INVALID_ARG,
                format!(
                    "unsupported options version {version} (this build supports \
                     {WS_TRANSCRIBE_OPTIONS_VERSION})"
                ),
            ));
        }
        if !(OPTS_HEADER_BYTES..=OPTS_V1_BYTES).contains(&size) || size % 4 != 0 {
            return Err((
                ERR_INVALID_ARG,
                format!(
                    "options struct_size {size} is invalid (must be {OPTS_HEADER_BYTES}..={OPTS_V1_BYTES} \
                     bytes and a multiple of 4)"
                ),
            ));
        }
        let words = std::slice::from_raw_parts(p as *const u32, (size / 4) as usize);
        let word = |i: usize| words.get(i).copied();
        let f32at = |i: usize| word(i).map(f32::from_bits);
        Ok(Some(DecodeOptions {
            flags: word(2).unwrap_or(0),
            beam_size: word(3).unwrap_or(0),
            temperature: f32at(4),
            temperature_inc: f32at(5),
            no_speech_thold: f32at(6),
            logprob_thold: f32at(7),
            entropy_thold: f32at(8),
        }))
    }
}

/// Parse a size/version-tagged `ws_context_options`. `Ok(Default)` for
/// NULL.
fn parse_context_opts(p: *const WsContextOptions) -> crate::CResult<ContextOptions> {
    if p.is_null() {
        return Ok(ContextOptions::default());
    }
    unsafe {
        let size = std::ptr::read(p as *const u32);
        let version = std::ptr::read((p as *const u32).add(1));
        if version != WS_CONTEXT_OPTIONS_VERSION {
            return Err((
                ERR_INVALID_ARG,
                format!(
                    "unsupported context options version {version} (this build supports \
                     {WS_CONTEXT_OPTIONS_VERSION})"
                ),
            ));
        }
        if !(OPTS_HEADER_BYTES..=CTX_OPTS_V1_BYTES).contains(&size) || size % 4 != 0 {
            return Err((
                ERR_INVALID_ARG,
                format!(
                    "context options struct_size {size} is invalid (must be {OPTS_HEADER_BYTES}..={CTX_OPTS_V1_BYTES} \
                     bytes and a multiple of 4)"
                ),
            ));
        }
        let words = std::slice::from_raw_parts(p as *const u32, (size / 4) as usize);
        let flags = words.get(2).copied().unwrap_or(0);
        let reserved = words.get(3).copied().unwrap_or(0);
        if reserved != 0 {
            return Err((
                ERR_INVALID_ARG,
                "context options reserved field must be 0".into(),
            ));
        }
        Ok(ContextOptions {
            dtw: flags & CTX_FLAG_DTW != 0,
        })
    }
}

/// Fill `opts` with this build's defaults (whisper.cpp's own values).
fn init_decode_opts(opts: &mut WsTranscribeOptions) {
    *opts = WsTranscribeOptions {
        struct_size: std::mem::size_of::<WsTranscribeOptions>() as u32,
        version: WS_TRANSCRIBE_OPTIONS_VERSION,
        flags: 0,
        beam_size: 0, // greedy
        temperature: 0.0,
        temperature_inc: 0.2,
        no_speech_thold: 0.6,
        logprob_thold: -1.0,
        entropy_thold: 2.4,
    };
}

#[no_mangle]
pub extern "C" fn ws_transcribe_options_init(opts: *mut WsTranscribeOptions) {
    if !opts.is_null() {
        let _ = guard(|| unsafe { init_decode_opts(&mut *opts) });
    }
}

#[no_mangle]
pub extern "C" fn ws_context_options_init(opts: *mut WsContextOptions) {
    if !opts.is_null() {
        let _ = guard(|| unsafe {
            *opts = WsContextOptions {
                struct_size: std::mem::size_of::<WsContextOptions>() as u32,
                version: WS_CONTEXT_OPTIONS_VERSION,
                flags: 0,
                reserved: 0,
            }
        });
    }
}

#[no_mangle]
pub extern "C" fn ws_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn ws_version_major() -> u32 {
    crate::VERSION_MAJOR
}

#[no_mangle]
pub extern "C" fn ws_version_minor() -> u32 {
    crate::VERSION_MINOR
}

#[no_mangle]
pub extern "C" fn ws_version_patch() -> u32 {
    crate::VERSION_PATCH
}

/// Load a ggml Whisper model and return a context handle (never 0), or
/// 0 on failure (see ws_last_error). Load once, transcribe many times.
/// Free with ws_context_free.
#[no_mangle]
pub extern "C" fn ws_context_create(model_path: *const c_char) -> u64 {
    ws_context_create_ex(model_path, std::ptr::null())
}

/// [`ws_context_create`] with size/version-tagged context options
/// (NULL = defaults; WS_CTX_FLAG_DTW enables DTW token timestamps).
#[no_mangle]
pub extern "C" fn ws_context_create_ex(
    model_path: *const c_char,
    opts: *const WsContextOptions,
) -> u64 {
    match guard(|| {
        let Some(path) = input(model_path, "model path") else {
            return 0;
        };
        let opts = match parse_context_opts(opts) {
            Ok(o) => o,
            Err((c, m)) => {
                set_error(c, &m);
                return 0;
            }
        };
        match fail(engine::create_context_with(&path, &opts)) {
            Some(h) => {
                clear_error();
                h
            }
            None => 0,
        }
    }) {
        Ok(h) => h,
        Err(_) => {
            set_error(ERR_INTERNAL, "internal panic caught at the FFI boundary");
            0
        }
    }
}

/// Free a context. Returns WS_OK, or WS_ERR_NOT_FOUND for a bad handle.
/// If another thread is mid-transcription on this handle, the context
/// is destroyed when that call finishes; the handle is invalid from
/// this call on either way.
#[no_mangle]
pub extern "C" fn ws_context_free(handle: u64) -> c_int {
    match guard(|| match engine::free_context(handle) {
        Ok(()) => {
            clear_error();
            WS_OK
        }
        Err((c, m)) => {
            set_error(c, &m);
            c
        }
    }) {
        Ok(c) => c,
        Err(_) => {
            set_error(ERR_INTERNAL, "internal panic caught at the FFI boundary");
            ERR_INTERNAL
        }
    }
}

/// Shared core of the WAV entry points: validate, decode, transcribe,
/// render JSON.
fn transcribe_wav_core(
    handle: u64,
    wav_path: *const c_char,
    lang: *const c_char,
    opts: &DecodeOptions,
) -> *mut c_char {
    let Some(wav_path) = input(wav_path, "wav path") else {
        return std::ptr::null_mut();
    };
    // lang is the one nullable input: null means auto-detect.
    let lang = if lang.is_null() {
        None
    } else {
        match input(lang, "language") {
            Some(l) => Some(l),
            None => return std::ptr::null_mut(),
        }
    };
    // Validate the language code before touching the file so a typo
    // fails fast with ERR_INVALID_ARG on every build.
    if let Err((c, m)) = engine::validate_language(lang.as_deref()) {
        set_error(c, &m);
        return std::ptr::null_mut();
    }
    let Some((samples, duration_ms)) = fail(audio::load_for_whisper(&wav_path)) else {
        return std::ptr::null_mut();
    };
    let Some(t) = fail(engine::transcribe(
        handle,
        &samples,
        duration_ms,
        lang.as_deref(),
        opts,
    )) else {
        return std::ptr::null_mut();
    };
    string_out(transcript_json(&t, opts.flags & FLAG_NO_SEGMENTS == 0))
}

/// Transcribe a WAV file; returns a caller-owned JSON string (free
/// with ws_free_string), or null on failure:
///
///   {"text": "...", "language": "en", "duration_ms": 11000,
///    "segments": [{"start_ms": 0, "end_ms": 11000, "text": "..."}]}
///
/// `lang`: a language code like "en" / "de", or null / "auto" / "" to
/// auto-detect. flags: WS_FLAG_TRANSLATE (decode to English),
/// WS_FLAG_NO_SEGMENTS (omit the segments array), WS_FLAG_WORD_TIMES
/// (per-segment "words" array). Unknown flag bits are ignored.
#[no_mangle]
pub extern "C" fn ws_transcribe_wav(
    handle: u64,
    wav_path: *const c_char,
    lang: *const c_char,
    flags: u32,
) -> *mut c_char {
    let opts = DecodeOptions {
        flags,
        ..DecodeOptions::default()
    };
    match guard(|| transcribe_wav_core(handle, wav_path, lang, &opts)) {
        Ok(p) => p,
        Err(_) => {
            set_error(ERR_INTERNAL, "internal panic caught at the FFI boundary");
            std::ptr::null_mut()
        }
    }
}

/// [`ws_transcribe_wav`] with size/version-tagged decoding options
/// (NULL = library defaults: greedy, no word times).
#[no_mangle]
pub extern "C" fn ws_transcribe_wav_ex(
    handle: u64,
    wav_path: *const c_char,
    lang: *const c_char,
    opts: *const WsTranscribeOptions,
) -> *mut c_char {
    match guard(|| {
        let opts = match parse_decode_opts(opts) {
            Ok(o) => o.unwrap_or_default(),
            Err((c, m)) => {
                set_error(c, &m);
                return std::ptr::null_mut();
            }
        };
        transcribe_wav_core(handle, wav_path, lang, &opts)
    }) {
        Ok(p) => p,
        Err(_) => {
            set_error(ERR_INTERNAL, "internal panic caught at the FFI boundary");
            std::ptr::null_mut()
        }
    }
}

/// Shared core of the PCM entry points. The samples slice is built
/// only after every documented limit has been checked.
fn transcribe_pcm_core(
    handle: u64,
    samples: *const f32,
    n_samples: u64,
    lang: *const c_char,
    opts: &DecodeOptions,
) -> *mut c_char {
    let lang = if lang.is_null() {
        None
    } else {
        match input(lang, "language") {
            Some(l) => Some(l),
            None => return std::ptr::null_mut(),
        }
    };
    if let Err((c, m)) = engine::validate_language(lang.as_deref()) {
        set_error(c, &m);
        return std::ptr::null_mut();
    }
    if samples.is_null() {
        set_error(ERR_INVALID_ARG, "samples must not be null");
        return std::ptr::null_mut();
    }
    if n_samples == 0 {
        set_error(ERR_INVALID_ARG, "sample count must be greater than 0");
        return std::ptr::null_mut();
    }
    if n_samples > audio::MAX_SAMPLES_16K as u64 {
        set_error(
            ERR_INVALID_ARG,
            &format!(
                "sample count {n_samples} exceeds the {} sample limit (WS_MAX_SAMPLES_16K)",
                audio::MAX_SAMPLES_16K
            ),
        );
        return std::ptr::null_mut();
    }
    // Contract checked: non-null,1..=MAX samples — now (and only now)
    // is it safe to form a slice.
    let slice = unsafe { std::slice::from_raw_parts(samples, n_samples as usize) };
    for (i, &s) in slice.iter().enumerate() {
        if !s.is_finite() {
            set_error(
                ERR_INVALID_ARG,
                &format!("sample at index {i} is not finite (NaN or infinity)"),
            );
            return std::ptr::null_mut();
        }
    }
    let duration_ms = n_samples * 1000 / audio::WHISPER_SAMPLE_RATE as u64;
    let Some(t) = fail(engine::transcribe(
        handle,
        slice,
        duration_ms,
        lang.as_deref(),
        opts,
    )) else {
        return std::ptr::null_mut();
    };
    string_out(transcript_json(&t, opts.flags & FLAG_NO_SEGMENTS == 0))
}

/// Transcribe a raw PCM buffer (mono, 16 kHz, 32-bit float, little-
/// endian; `n_samples` counts samples, not bytes). The buffer is only
/// read during this call; the caller keeps ownership. See
/// include/whisper.h for the full contract. Same JSON and flags as
/// ws_transcribe_wav.
#[no_mangle]
pub extern "C" fn ws_transcribe_pcm(
    handle: u64,
    samples: *const f32,
    n_samples: u64,
    lang: *const c_char,
    flags: u32,
) -> *mut c_char {
    let opts = DecodeOptions {
        flags,
        ..DecodeOptions::default()
    };
    match guard(|| transcribe_pcm_core(handle, samples, n_samples, lang, &opts)) {
        Ok(p) => p,
        Err(_) => {
            set_error(ERR_INTERNAL, "internal panic caught at the FFI boundary");
            std::ptr::null_mut()
        }
    }
}

/// [`ws_transcribe_pcm`] with size/version-tagged decoding options
/// (NULL = library defaults).
#[no_mangle]
pub extern "C" fn ws_transcribe_pcm_ex(
    handle: u64,
    samples: *const f32,
    n_samples: u64,
    lang: *const c_char,
    opts: *const WsTranscribeOptions,
) -> *mut c_char {
    match guard(|| {
        let opts = match parse_decode_opts(opts) {
            Ok(o) => o.unwrap_or_default(),
            Err((c, m)) => {
                set_error(c, &m);
                return std::ptr::null_mut();
            }
        };
        transcribe_pcm_core(handle, samples, n_samples, lang, &opts)
    }) {
        Ok(p) => p,
        Err(_) => {
            set_error(ERR_INTERNAL, "internal panic caught at the FFI boundary");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn ws_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = guard(|| unsafe {
            drop(CString::from_raw(ptr));
        });
    }
}

#[no_mangle]
pub extern "C" fn ws_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().1.as_ptr())
}

#[no_mangle]
pub extern "C" fn ws_last_error_code() -> c_int {
    LAST_ERROR.with(|e| e.borrow().0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    fn cs(s: &str) -> CString {
        CString::new(s).unwrap()
    }

    /// Current thread-local error message as a Rust String.
    fn last_error() -> String {
        String::from_utf8_lossy(unsafe { CStr::from_ptr(ws_last_error()) }.to_bytes()).into_owned()
    }

    #[test]
    fn ffi_contract() {
        assert!(!ws_version().is_null());
        assert_eq!(
            ws_version_major().to_string(),
            env!("CARGO_PKG_VERSION_MAJOR")
        );
        assert_eq!(
            ws_version_minor().to_string(),
            env!("CARGO_PKG_VERSION_MINOR")
        );
        assert_eq!(
            ws_version_patch().to_string(),
            env!("CARGO_PKG_VERSION_PATCH")
        );

        // Null model path -> INVALID_ARG, no handle.
        assert_eq!(ws_context_create(ptr::null()), 0);
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);

        // Missing model file -> NOT_FOUND on every build flavor.
        assert_eq!(ws_context_create(cs("no/such/model.bin").as_ptr()), 0);
        assert_eq!(ws_last_error_code(), crate::ERR_NOT_FOUND);

        // Freeing an unknown handle -> NOT_FOUND.
        assert_eq!(ws_context_free(424_242), crate::ERR_NOT_FOUND as c_int);

        // Transcribe on an unknown handle -> null + NOT_FOUND.
        // (A real temp WAV is needed to get past audio loading.)
        let wav = std::env::temp_dir().join(format!("ws-ffi-test-{}.wav", std::process::id()));
        std::fs::write(&wav, tiny_wav_bytes()).unwrap();
        let p = ws_transcribe_wav(424_242, cs(wav.to_str().unwrap()).as_ptr(), ptr::null(), 0);
        assert!(p.is_null());
        assert_eq!(ws_last_error_code(), crate::ERR_NOT_FOUND);
        let _ = std::fs::remove_file(&wav);

        // Null wav path -> INVALID_ARG.
        assert!(ws_transcribe_wav(1, ptr::null(), ptr::null(), 0).is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);

        ws_free_string(ptr::null_mut());
    }

    #[test]
    fn pcm_contract_is_validated_before_any_slice() {
        // Null samples.
        assert!(ws_transcribe_pcm(1, ptr::null(), 16, ptr::null(), 0).is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        assert!(last_error().contains("null"));

        // Zero samples.
        let dummy = [0.0f32; 4];
        assert!(ws_transcribe_pcm(1, dummy.as_ptr(), 0, ptr::null(), 0).is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);

        // Over the sample limit — rejected before reading the buffer,
        // so a bogus pointer past the end is never touched.
        let bogus = 1usize as *const f32;
        assert!(
            ws_transcribe_pcm(1, bogus, audio::MAX_SAMPLES_16K as u64 + 1, ptr::null(), 0)
                .is_null()
        );
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        assert!(last_error().contains("WS_MAX_SAMPLES_16K"));

        // Non-finite sample.
        let bad = [0.0f32, f32::NAN];
        assert!(ws_transcribe_pcm(1, bad.as_ptr(), 2, ptr::null(), 0).is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        assert!(last_error().contains("index 1"));

        // Valid buffer + unknown handle -> NOT_FOUND (past all
        // argument validation).
        let ok = [0.0f32; 16];
        assert!(ws_transcribe_pcm(424_242, ok.as_ptr(), 16, ptr::null(), 0).is_null());
        assert_eq!(ws_last_error_code(), crate::ERR_NOT_FOUND);
    }

    #[test]
    fn language_format_is_checked_before_audio_loading() {
        // Bad language + missing file: the language error wins.
        let p = ws_transcribe_wav(
            1,
            cs("no/such/file.wav").as_ptr(),
            cs("ENGLISH").as_ptr(),
            0,
        );
        assert!(p.is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        assert!(last_error().contains("language code"));
    }

    #[test]
    fn options_struct_version_and_size_are_checked() {
        let wav = std::env::temp_dir().join(format!("ws-opts-test-{}.wav", std::process::id()));
        std::fs::write(&wav, tiny_wav_bytes()).unwrap();

        // Wrong version.
        let mut o = WsTranscribeOptions {
            struct_size: 36,
            version: 99,
            flags: 0,
            beam_size: 0,
            temperature: 0.0,
            temperature_inc: 0.0,
            no_speech_thold: 0.0,
            logprob_thold: 0.0,
            entropy_thold: 0.0,
        };
        let p = ws_transcribe_wav_ex(1, cs(wav.to_str().unwrap()).as_ptr(), ptr::null(), &o);
        assert!(p.is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        assert!(last_error().contains("version 99"));

        // Too-small struct_size.
        o.struct_size = 4;
        o.version = WS_TRANSCRIBE_OPTIONS_VERSION;
        let p = ws_transcribe_wav_ex(1, cs(wav.to_str().unwrap()).as_ptr(), ptr::null(), &o);
        assert!(p.is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);

        // struct_size beyond this build's struct.
        o.struct_size = 40;
        let p = ws_transcribe_wav_ex(1, cs(wav.to_str().unwrap()).as_ptr(), ptr::null(), &o);
        assert!(p.is_null());
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);

        // NULL opts = defaults; still fails on the unknown handle with
        // NOT_FOUND (i.e. NULL is accepted, not a usage error).
        let p = ws_transcribe_wav_ex(
            424_242,
            cs(wav.to_str().unwrap()).as_ptr(),
            ptr::null(),
            ptr::null(),
        );
        assert!(p.is_null());
        assert_eq!(ws_last_error_code(), crate::ERR_NOT_FOUND);
        let _ = std::fs::remove_file(&wav);

        // Context options: wrong version, bad reserved, NULL = ok.
        let mut c = WsContextOptions {
            struct_size: 16,
            version: 7,
            flags: 0,
            reserved: 0,
        };
        assert_eq!(
            ws_context_create_ex(cs("no/such/model.bin").as_ptr(), &c),
            0
        );
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        c.version = WS_CONTEXT_OPTIONS_VERSION;
        c.reserved = 1;
        assert_eq!(
            ws_context_create_ex(cs("no/such/model.bin").as_ptr(), &c),
            0
        );
        assert_eq!(ws_last_error_code(), ERR_INVALID_ARG);
        // NULL opts: file check still wins with NOT_FOUND.
        assert_eq!(
            ws_context_create_ex(cs("no/such/model.bin").as_ptr(), ptr::null()),
            0
        );
        assert_eq!(ws_last_error_code(), crate::ERR_NOT_FOUND);
    }

    #[test]
    fn options_init_fills_defaults() {
        let mut o = std::mem::MaybeUninit::<WsTranscribeOptions>::zeroed();
        ws_transcribe_options_init(o.as_mut_ptr());
        let o = unsafe { o.assume_init() };
        assert_eq!(o.struct_size, 36);
        assert_eq!(o.version, WS_TRANSCRIBE_OPTIONS_VERSION);
        assert_eq!(o.flags, 0);
        assert_eq!(o.beam_size, 0);
        assert_eq!(o.temperature, 0.0);
        assert_eq!(o.temperature_inc, 0.2);
        assert_eq!(o.no_speech_thold, 0.6);
        assert_eq!(o.logprob_thold, -1.0);
        assert_eq!(o.entropy_thold, 2.4);

        let mut c = std::mem::MaybeUninit::<WsContextOptions>::zeroed();
        ws_context_options_init(c.as_mut_ptr());
        let c = unsafe { c.assume_init() };
        assert_eq!(c.struct_size, 16);
        assert_eq!(c.version, WS_CONTEXT_OPTIONS_VERSION);
        assert_eq!(c.flags, 0);
        assert_eq!(c.reserved, 0);

        // NULL is a documented no-op.
        ws_transcribe_options_init(ptr::null_mut());
        ws_context_options_init(ptr::null_mut());
    }

    #[test]
    fn header_flags_and_versions_match_rust() {
        let h = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/include/whisper.h"))
            .unwrap();
        for (name, val) in [
            ("WS_FLAG_TRANSLATE", crate::FLAG_TRANSLATE as u64),
            ("WS_FLAG_NO_SEGMENTS", crate::FLAG_NO_SEGMENTS as u64),
            ("WS_FLAG_WORD_TIMES", crate::FLAG_WORD_TIMES as u64),
            ("WS_CTX_FLAG_DTW", CTX_FLAG_DTW as u64),
            (
                "WS_TRANSCRIBE_OPTIONS_VERSION",
                WS_TRANSCRIBE_OPTIONS_VERSION as u64,
            ),
            (
                "WS_CONTEXT_OPTIONS_VERSION",
                WS_CONTEXT_OPTIONS_VERSION as u64,
            ),
        ] {
            let parsed = crate::c_header::define_value(&h, name)
                .unwrap_or_else(|| panic!("include/whisper.h must define {name} as an integer"));
            assert_eq!(parsed, val, "{name} out of sync between header and Rust");
        }
    }

    /// Half a second of 16 kHz mono PCM silence as a WAVE file.
    fn tiny_wav_bytes() -> Vec<u8> {
        let frames = 8_000usize;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&((36 + frames * 2) as u32).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&16_000u32.to_le_bytes());
        v.extend_from_slice(&32_000u32.to_le_bytes());
        v.extend_from_slice(&2u16.to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&((frames * 2) as u32).to_le_bytes());
        v.resize(v.len() + frames * 2, 0);
        v
    }

    #[cfg(not(ws_engine))]
    #[test]
    fn engine_absent_reports_not_supported() {
        // An existing (dummy) model file passes the NOT_FOUND check and
        // reaches the engine stub.
        let f = std::env::temp_dir().join(format!("ws-dummy-model-{}.bin", std::process::id()));
        std::fs::write(&f, b"not a real model").unwrap();
        assert_eq!(ws_context_create(cs(f.to_str().unwrap()).as_ptr()), 0);
        assert_eq!(ws_last_error_code(), crate::ERR_NOT_SUPPORTED);
        let _ = std::fs::remove_file(&f);
    }
}
