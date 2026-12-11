//! Engine: context registry + the whisper.cpp integration.
//!
//! Contexts are opaque u64 handles into a process-wide registry (the
//! FastSearch pattern): the registry lock is held only to clone the
//! per-context `Arc<Mutex<Context>>` out, never during transcription,
//! so distinct contexts transcribe in parallel while one context is
//! used by at most one thread at a time (a caller that shares a handle
//! across threads gets serialized calls, never corruption).
//!
//! When whisper.cpp was not vendored at build time (`cfg(ws_engine)`
//! off), creation reports ERR_NOT_SUPPORTED after the caller's inputs
//! have been validated — argument and file-existence errors keep their
//! precise codes on every build.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{CResult, Transcript, ERR_INTERNAL, ERR_INVALID_ARG, ERR_NOT_FOUND};
#[cfg(ws_engine)]
use crate::{Segment, Word};

/// Per-call decoding options. Defaults preserve the v0.1 greedy,
/// no-word-times behavior; `None` knobs are left at whisper.cpp's own
/// `whisper_full_default_params` values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodeOptions {
    /// Raw `WS_FLAG_*` bits (translate / word-times matter here;
    /// no-segments is applied at the JSON layer).
    pub flags: u32,
    /// 0 = greedy (default); 1..=64 = beam search width.
    pub beam_size: u32,
    pub temperature: Option<f32>,
    pub temperature_inc: Option<f32>,
    pub no_speech_thold: Option<f32>,
    pub logprob_thold: Option<f32>,
    pub entropy_thold: Option<f32>,
}

impl DecodeOptions {
    pub fn translate(&self) -> bool {
        self.flags & crate::FLAG_TRANSLATE != 0
    }
    pub fn word_times(&self) -> bool {
        self.flags & crate::FLAG_WORD_TIMES != 0
    }
}

/// Per-context creation options (apply at model-load time).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContextOptions {
    /// Enable DTW token timestamps (separately tested from
    /// `WS_FLAG_WORD_TIMES`; costs whisper.cpp's DTW memory + compute).
    pub dtw: bool,
}

/// Largest beam width accepted (whisper allocates per beam step).
pub const MAX_BEAM_SIZE: u32 = 64;

pub struct Context {
    /// Path the model was loaded from (kept for error messages).
    model_path: String,
    #[cfg(ws_engine)]
    raw: *mut sys::WhisperContext,
}

// The raw whisper context is owned by exactly this struct and only ever
// touched while holding the per-context Mutex in the registry below.
#[cfg(ws_engine)]
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        #[cfg(ws_engine)]
        unsafe {
            sys::whisper_free(self.raw);
        }
    }
}

fn registry() -> &'static Mutex<HashMap<u64, Arc<Mutex<Context>>>> {
    static REG: OnceLock<Mutex<HashMap<u64, Arc<Mutex<Context>>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

fn lookup(handle: u64) -> CResult<Arc<Mutex<Context>>> {
    registry()
        .lock()
        .map_err(|_| (ERR_INTERNAL, "context registry lock poisoned".into()))?
        .get(&handle)
        .cloned()
        .ok_or((ERR_NOT_FOUND, format!("no such context handle: {handle}")))
}

/// Validate a language argument before anything else: `None` (null),
/// `""` and `"auto"` all mean auto-detect; anything else must be a
/// syntactically valid whisper language code (2–3 lowercase ASCII
/// letters). Engine builds additionally check the code against
/// whisper's own table in [`run`].
pub fn validate_language(lang: Option<&str>) -> CResult<Option<String>> {
    let Some(l) = lang else {
        return Ok(None);
    };
    if l.is_empty() || l == "auto" {
        return Ok(None);
    }
    let ok = (2..=3).contains(&l.len()) && l.bytes().all(|b| b.is_ascii_lowercase());
    if !ok {
        return Err((
            ERR_INVALID_ARG,
            format!(
                "invalid language code '{l}' (expected 2-3 lowercase letters like \"en\", \
                 or null/\"auto\" for detection)"
            ),
        ));
    }
    Ok(Some(l.to_string()))
}

/// Load a model and register a context; returns its handle (never 0).
/// The caller (ffi) has already verified the path argument itself; the
/// file must exist on every build so a typo'd path is ERR_NOT_FOUND,
/// not a misleading NOT_SUPPORTED.
pub fn create_context(model_path: &str) -> CResult<u64> {
    create_context_with(model_path, &ContextOptions::default())
}

/// [`create_context`] with per-context options (e.g. DTW).
pub fn create_context_with(model_path: &str, opts: &ContextOptions) -> CResult<u64> {
    if !std::path::Path::new(model_path).is_file() {
        return Err((
            ERR_NOT_FOUND,
            format!("model file not found: '{model_path}'"),
        ));
    }
    let ctx = load_context(model_path, opts)?;
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::SeqCst);
    registry()
        .lock()
        .map_err(|_| (ERR_INTERNAL, "context registry lock poisoned".into()))?
        .insert(handle, Arc::new(Mutex::new(ctx)));
    Ok(handle)
}

/// Free a context. Unknown handles are ERR_NOT_FOUND.
pub fn free_context(handle: u64) -> CResult<()> {
    let removed = registry()
        .lock()
        .map_err(|_| (ERR_INTERNAL, "context registry lock poisoned".into()))?
        .remove(&handle);
    match removed {
        // The Arc may still be alive inside an in-flight call on
        // another thread; the Context (and its whisper context) drops
        // when that call finishes. From here on the handle is invalid.
        Some(_) => Ok(()),
        None => Err((ERR_NOT_FOUND, format!("no such context handle: {handle}"))),
    }
}

/// Transcribe 16 kHz mono f32 samples with the given context.
/// `lang`: None (or "auto"/"") = auto-detect. Decoding follows `opts`
/// (greedy + no word times when defaulted — the v0.1 behavior).
pub fn transcribe(
    handle: u64,
    samples: &[f32],
    duration_ms: u64,
    lang: Option<&str>,
    opts: &DecodeOptions,
) -> CResult<Transcript> {
    let lang = validate_language(lang)?;
    let arc = lookup(handle)?;
    let ctx = arc
        .lock()
        .map_err(|_| (ERR_INTERNAL, "context lock poisoned".into()))?;
    run(&ctx, samples, duration_ms, lang.as_deref(), opts)
}

#[cfg(not(ws_engine))]
fn load_context(model_path: &str, _opts: &ContextOptions) -> CResult<Context> {
    let _ = model_path;
    Err((
        crate::ERR_NOT_SUPPORTED,
        "this build has no whisper engine: the vendored whisper.cpp sources were absent at \
         build time (run fetch.sh / fetch.ps1 and rebuild)"
            .into(),
    ))
}

#[cfg(not(ws_engine))]
fn run(
    ctx: &Context,
    _samples: &[f32],
    _duration_ms: u64,
    _lang: Option<&str>,
    _opts: &DecodeOptions,
) -> CResult<Transcript> {
    let _ = &ctx.model_path;
    Err((
        crate::ERR_NOT_SUPPORTED,
        "this build has no whisper engine (vendored sources absent at build time)".into(),
    ))
}

/// Engine log policy. whisper.cpp and ggml default to printing INFO
/// chatter straight to stderr, which would surface in every host app;
/// this module makes engine logging strictly opt-in via `WHISPER_LOG`
/// and bounded (per line upstream: whisper 1 KiB, ggml 128 B; per
/// process: `LINE_CAP` lines, then one notice).
#[cfg(ws_engine)]
mod logging {
    use super::sys;
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
    use std::sync::Once;

    /// Minimum ggml/whisper level forwarded to stderr. `i32::MAX` =
    /// silent. ggml levels: DEBUG=1 INFO=2 WARN=3 ERROR=4 CONT=5.
    static MIN_LEVEL: AtomicI32 = AtomicI32::new(i32::MAX);
    static LINES: AtomicU64 = AtomicU64::new(0);
    const LINE_CAP: u64 = 500;

    /// Minimum level forwarded for a `WHISPER_LOG` value. Pure so the
    /// policy is unit-testable: unset / "0" / unrecognized = OFF.
    pub fn min_level(env: Option<&str>) -> i32 {
        match env {
            Some("1") => 3, // warnings + errors
            Some("2") => 2, // + info
            _ => i32::MAX,  // silent: engine logging is opt-in
        }
    }

    /// Callback installed for both ggml and whisper. Bounded: at most
    /// `LINE_CAP` lines per process, then a single notice.
    pub extern "C" fn forward(level: c_int, text: *const c_char, _ud: *mut c_void) {
        if text.is_null() || level < MIN_LEVEL.load(Ordering::Relaxed) {
            return;
        }
        let prev = LINES.fetch_add(1, Ordering::Relaxed);
        if prev > LINE_CAP {
            return;
        }
        let line = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        if prev == LINE_CAP {
            eprintln!(
                "whisper: log line limit reached ({LINE_CAP}); further engine logs suppressed"
            );
            return;
        }
        if line.ends_with('\n') {
            eprint!("{line}");
        } else {
            eprintln!("{line}");
        }
    }

    /// Install the opt-in logger once, before the first model load.
    pub fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let env = std::env::var("WHISPER_LOG").ok();
            MIN_LEVEL.store(min_level(env.as_deref()), Ordering::Relaxed);
            unsafe {
                sys::ggml_log_set(Some(forward), std::ptr::null_mut());
                sys::whisper_log_set(Some(forward), std::ptr::null_mut());
            }
        });
    }
}

/// `whisper_alignment_heads_preset` values from whisper.cpp v1.9.5's
/// include/whisper.h (the pinned engine — recheck on a version bump).
#[cfg(ws_engine)]
mod aheads {
    pub const NONE: i32 = 0;
    pub const N_TOP_MOST: i32 = 1;
    pub const TINY_EN: i32 = 3;
    pub const TINY: i32 = 4;
    pub const BASE_EN: i32 = 5;
    pub const BASE: i32 = 6;
    pub const SMALL_EN: i32 = 7;
    pub const SMALL: i32 = 8;
    pub const MEDIUM_EN: i32 = 9;
    pub const MEDIUM: i32 = 10;
    pub const LARGE_V1: i32 = 11;
    pub const LARGE_V2: i32 = 12;
    pub const LARGE_V3: i32 = 13;
    pub const LARGE_V3_TURBO: i32 = 14;
}

/// Pick the DTW alignment-heads preset for a model file. whisper.cpp
/// refuses `WHISPER_AHEADS_NONE` when `dtw_token_timestamps` is on, so
/// we mirror whisper-cli: recognize the usual `ggml-<size>.bin` naming
/// (most specific first), and fall back to the model-agnostic
/// top-most-layer preset with `dtw_n_top = 1` for anything else.
/// Returns `(preset, dtw_n_top)`.
#[cfg(ws_engine)]
fn dtw_preset_for(model_path: &str) -> (i32, i32) {
    let name = model_path.to_ascii_lowercase();
    let table: [(&str, i32); 15] = [
        ("tiny.en", aheads::TINY_EN),
        ("tiny", aheads::TINY),
        ("base.en", aheads::BASE_EN),
        ("base", aheads::BASE),
        ("small.en", aheads::SMALL_EN),
        ("small", aheads::SMALL),
        ("medium.en", aheads::MEDIUM_EN),
        ("medium", aheads::MEDIUM),
        ("large-v3-turbo", aheads::LARGE_V3_TURBO),
        ("large.v3.turbo", aheads::LARGE_V3_TURBO),
        ("large-v3", aheads::LARGE_V3),
        ("large.v3", aheads::LARGE_V3),
        ("large-v2", aheads::LARGE_V2),
        ("large.v2", aheads::LARGE_V2),
        ("large-v1", aheads::LARGE_V1),
    ];
    for (needle, preset) in table {
        if name.contains(needle) {
            return (preset, -1);
        }
    }
    (aheads::N_TOP_MOST, 1)
}

#[cfg(ws_engine)]
fn load_context(model_path: &str, opts: &ContextOptions) -> CResult<Context> {
    use std::ffi::CString;
    logging::install();
    // whisper_init_from_file touches ggml/whisper process-global state.
    // Loading models from several threads at once corrupted the heap in
    // the parallel e2e suite (STATUS_HEAP_CORRUPTION), so model loads
    // are serialized here; transcription of distinct contexts stays
    // parallel as documented.
    static INIT_LOCK: Mutex<()> = Mutex::new(());
    let _init_guard = INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let c_path = CString::new(model_path).map_err(|_| {
        (
            crate::ERR_INVALID_ARG,
            "model path contains a NUL byte".into(),
        )
    })?;
    let mut cparams = unsafe { sys::whisper_context_default_params() };
    // CPU-only build: say so explicitly so behavior never depends on
    // whichever GPU backends happen to be compiled in.
    cparams.use_gpu = false;
    cparams.flash_attn = false;
    cparams.dtw_token_timestamps = opts.dtw;
    if opts.dtw {
        // whisper_init fails outright on DTW with the default
        // WHISPER_AHEADS_NONE preset (see aheads_masks_init).
        let (preset, n_top) = dtw_preset_for(model_path);
        debug_assert_ne!(preset, aheads::NONE, "DTW preset must never be NONE");
        cparams.dtw_aheads_preset = preset;
        cparams.dtw_n_top = n_top;
    }
    let raw = unsafe { sys::whisper_init_from_file_with_params(c_path.as_ptr(), cparams) };
    if raw.is_null() {
        return Err((
            crate::ERR_PLATFORM,
            format!("failed to load model '{model_path}' (not a ggml Whisper model?)"),
        ));
    }
    Ok(Context {
        model_path: model_path.to_string(),
        raw,
    })
}

/// Group one segment's token timestamps into words on whitespace
/// boundaries. Whisper prints bracketed specials ("[BLANK]" …) and
/// whitespace-only tokens; both are skipped. Word start/end come from
/// the first/last contributing token (10 ms ticks → ms), clamped to the
/// segment so callers can rely on `seg.start_ms <= word <= seg.end_ms`.
#[cfg(ws_engine)]
fn segment_words(
    ctx: *mut sys::WhisperContext,
    seg: i32,
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> Vec<Word> {
    unsafe {
        let n = sys::whisper_full_n_tokens(ctx, seg);
        let mut words = Vec::new();
        let mut cur: Option<(String, u64, u64)> = None;
        for t in 0..n.max(0) {
            let p = sys::whisper_full_get_token_text(ctx, seg, t);
            if p.is_null() {
                continue;
            }
            let text = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
            let special = text.starts_with('[') && text.ends_with(']');
            if special {
                continue;
            }
            if text.trim().is_empty() {
                // Whitespace-only token: word boundary, nothing to add.
                if let Some((w, s, e)) = cur.take() {
                    push_word(&mut words, w, s, e, seg_start_ms, seg_end_ms);
                }
                continue;
            }
            let t0 = sys::whisper_full_get_token_t0(ctx, seg, t).max(0) as u64 * 10;
            let t1 = sys::whisper_full_get_token_t1(ctx, seg, t).max(0) as u64 * 10;
            let starts_word = text.starts_with(|c: char| c.is_whitespace());
            match cur.take() {
                Some((w, s, e)) if starts_word => {
                    push_word(&mut words, w, s, e, seg_start_ms, seg_end_ms);
                    cur = Some((text.trim_start().to_string(), t0, t1.max(e)));
                }
                Some((w, s, e)) => {
                    let mut w = w;
                    w.push_str(&text);
                    cur = Some((w, s, e.max(t1)));
                }
                None => {
                    cur = Some((text.trim_start().to_string(), t0, t1));
                }
            }
        }
        if let Some((w, s, e)) = cur.take() {
            push_word(&mut words, w, s, e, seg_start_ms, seg_end_ms);
        }
        words
    }
}

#[cfg(ws_engine)]
fn push_word(
    out: &mut Vec<Word>,
    word: String,
    start_ms: u64,
    end_ms: u64,
    seg_start_ms: u64,
    seg_end_ms: u64,
) {
    let word = word.trim().to_string();
    if word.is_empty() {
        return;
    }
    let start_ms = start_ms.clamp(seg_start_ms, seg_end_ms);
    let end_ms = end_ms.clamp(start_ms, seg_end_ms);
    out.push(Word {
        word,
        start_ms,
        end_ms,
    });
}

#[cfg(ws_engine)]
fn run(
    ctx: &Context,
    samples: &[f32],
    duration_ms: u64,
    lang: Option<&str>,
    opts: &DecodeOptions,
) -> CResult<Transcript> {
    use std::ffi::{CStr, CString};
    if samples.len() > i32::MAX as usize {
        return Err((
            ERR_INVALID_ARG,
            "audio is too long for one transcription call".into(),
        ));
    }
    if opts.beam_size > MAX_BEAM_SIZE {
        return Err((
            ERR_INVALID_ARG,
            format!(
                "beam size {} exceeds the maximum of {MAX_BEAM_SIZE}",
                opts.beam_size
            ),
        ));
    }
    for (name, v) in [
        ("temperature", opts.temperature),
        ("temperature_inc", opts.temperature_inc),
        ("no_speech_thold", opts.no_speech_thold),
        ("logprob_thold", opts.logprob_thold),
        ("entropy_thold", opts.entropy_thold),
    ] {
        if let Some(v) = v {
            if !v.is_finite() {
                return Err((
                    ERR_INVALID_ARG,
                    format!("{name} must be a finite number, got {v}"),
                ));
            }
        }
    }
    // no_speech_thold compares against a probability: outside [0, 1]
    // it can never mean what the caller thinks.
    if let Some(v) = opts.no_speech_thold {
        if !(0.0..=1.0).contains(&v) {
            return Err((
                ERR_INVALID_ARG,
                format!("no_speech_thold must be within 0..=1, got {v}"),
            ));
        }
    }
    let _ = &ctx.model_path;

    // Language: validate against whisper's own table (whisper_lang_id
    // returns -1 for anything unknown) — never let a bad code fall
    // through to auto-detection.
    let lang_c = match lang {
        Some(l) => {
            let c = CString::new(l)
                .map_err(|_| (ERR_INVALID_ARG, "language contains a NUL byte".into()))?;
            let id = unsafe { sys::whisper_lang_id(c.as_ptr()) };
            if id < 0 {
                return Err((ERR_INVALID_ARG, format!("unknown language code '{l}'")));
            }
            Some(c)
        }
        None => None,
    };
    let multilingual = unsafe { sys::whisper_is_multilingual(ctx.raw) } != 0;
    if let Some(forced) = lang_c.as_ref() {
        if !multilingual {
            // An English-only model has exactly one language; forcing
            // anything else would silently transcribe English anyway.
            let forced_str = unsafe { CStr::from_ptr(forced.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if forced_str != "en" {
                return Err((
                    ERR_INVALID_ARG,
                    format!(
                        "model is English-only; language must be \"en\" (got \"{forced_str}\")"
                    ),
                ));
            }
        }
    }

    let strategy = if opts.beam_size > 0 {
        sys::WHISPER_SAMPLING_BEAM_SEARCH
    } else {
        sys::WHISPER_SAMPLING_GREEDY
    };
    // Values always come from whisper's own *_default_params(); we only
    // override knobs the caller actually set.
    let mut params = unsafe { sys::whisper_full_default_params(strategy) };
    params.translate = opts.translate();
    params.print_special = false;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.n_threads = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(1)
        .clamp(1, 8);
    if opts.beam_size > 0 {
        params.beam_search.beam_size = opts.beam_size as i32;
    }
    if let Some(v) = opts.temperature {
        params.temperature = v;
    }
    if let Some(v) = opts.temperature_inc {
        params.temperature_inc = v;
    }
    if let Some(v) = opts.no_speech_thold {
        params.no_speech_thold = v;
    }
    if let Some(v) = opts.logprob_thold {
        params.logprob_thold = v;
    }
    if let Some(v) = opts.entropy_thold {
        params.entropy_thold = v;
    }
    params.token_timestamps = opts.word_times();
    params.language = lang_c
        .as_ref()
        .map(|c| c.as_ptr())
        .unwrap_or(std::ptr::null());

    let rc = unsafe { sys::whisper_full(ctx.raw, params, samples.as_ptr(), samples.len() as i32) };
    if rc != 0 {
        return Err((
            crate::ERR_PLATFORM,
            format!("whisper_full failed with code {rc} (bad language code? corrupt model?)"),
        ));
    }
    let n = unsafe { sys::whisper_full_n_segments(ctx.raw) };
    let mut segments = Vec::with_capacity(n.max(0) as usize);
    let mut text = String::new();
    for i in 0..n {
        // whisper timestamps are in 10 ms ticks.
        let t0 = unsafe { sys::whisper_full_get_segment_t0(ctx.raw, i) };
        let t1 = unsafe { sys::whisper_full_get_segment_t1(ctx.raw, i) };
        let start_ms = (t0.max(0) as u64) * 10;
        let end_ms = (t1.max(0) as u64) * 10;
        let seg_text = unsafe {
            let p = sys::whisper_full_get_segment_text(ctx.raw, i);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        let words = if opts.word_times() {
            Some(segment_words(ctx.raw, i, start_ms, end_ms))
        } else {
            None
        };
        text.push_str(&seg_text);
        segments.push(Segment {
            start_ms,
            end_ms,
            text: seg_text,
            words,
        });
    }

    // Reported language: forced code when the caller pinned one;
    // "en" by definition for English-only models (whisper's detector
    // still runs on them and can misreport — verified: tiny.en on the
    // JFK clip says "sq"); otherwise real detection, and a detection
    // failure is an error, never a guessed "en".
    let language = if let Some(forced) = lang_c.as_ref() {
        unsafe { CStr::from_ptr(forced.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    } else if !multilingual {
        "en".to_string()
    } else {
        let lang_id = unsafe { sys::whisper_full_lang_id(ctx.raw) };
        let p = unsafe { sys::whisper_lang_str(lang_id) };
        if lang_id < 0 || p.is_null() {
            return Err((
                crate::ERR_PLATFORM,
                "language detection failed (no language id from the engine)".into(),
            ));
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    };

    Ok(Transcript {
        text: text.trim().to_string(),
        language,
        duration_ms,
        segments,
    })
}

/// Hand-declared whisper.cpp C API (pinned version: see pins.txt).
///
/// The two params structs are mirrored from the vendored whisper.h and
/// locked with compile-time size/offset assertions taken from a C probe
/// compiled against that exact header — if a version bump changes the
/// layout, the build fails here instead of corrupting memory. Values
/// always come from whisper's own *_default_params() constructors; this
/// code only mutates named fields.
/// whisper_full()/whisper_full_get_segment_* are documented "not thread
/// safe for the same context" — the registry's per-context Mutex is
/// what upholds that.
#[cfg(ws_engine)]
mod sys {
    #![allow(non_camel_case_types, dead_code)]
    use std::ffi::c_void;
    use std::os::raw::{c_char, c_int};

    pub enum WhisperContext {}

    pub const WHISPER_SAMPLING_GREEDY: c_int = 0;
    pub const WHISPER_SAMPLING_BEAM_SEARCH: c_int = 1;

    #[repr(C)]
    pub struct WhisperAhead {
        pub n_text_layer: c_int,
        pub n_head: c_int,
    }

    #[repr(C)]
    pub struct WhisperAheads {
        pub n_heads: usize,
        pub heads: *const WhisperAhead,
    }

    #[repr(C)]
    pub struct WhisperContextParams {
        pub use_gpu: bool,
        pub flash_attn: bool,
        pub gpu_device: c_int,
        pub dtw_token_timestamps: bool,
        pub dtw_aheads_preset: c_int, // enum whisper_alignment_heads_preset
        pub dtw_n_top: c_int,
        pub dtw_aheads: WhisperAheads,
        pub dtw_mem_size: usize,
    }

    #[repr(C)]
    pub struct WhisperVadParams {
        pub threshold: f32,
        pub min_speech_duration_ms: c_int,
        pub min_silence_duration_ms: c_int,
        pub max_speech_duration_s: f32,
        pub speech_pad_ms: c_int,
        pub samples_overlap: f32,
    }

    #[repr(C)]
    pub struct WhisperFullParams {
        pub strategy: c_int, // enum whisper_sampling_strategy
        pub n_threads: c_int,
        pub n_max_text_ctx: c_int,
        pub offset_ms: c_int,
        pub duration_ms: c_int,
        pub translate: bool,
        pub no_context: bool,
        pub no_timestamps: bool,
        pub single_segment: bool,
        pub print_special: bool,
        pub print_progress: bool,
        pub print_realtime: bool,
        pub print_timestamps: bool,
        pub token_timestamps: bool,
        pub thold_pt: f32,
        pub thold_ptsum: f32,
        pub max_len: c_int,
        pub split_on_word: bool,
        pub max_tokens: c_int,
        pub debug_mode: bool,
        pub audio_ctx: c_int,
        pub tdrz_enable: bool,
        pub suppress_regex: *const c_char,
        pub initial_prompt: *const c_char,
        pub carry_initial_prompt: bool,
        pub prompt_tokens: *const c_int, // const whisper_token *
        pub prompt_n_tokens: c_int,
        pub language: *const c_char,
        pub detect_language: bool,
        pub suppress_blank: bool,
        pub suppress_nst: bool,
        pub temperature: f32,
        pub max_initial_ts: f32,
        pub length_penalty: f32,
        pub temperature_inc: f32,
        pub entropy_thold: f32,
        pub logprob_thold: f32,
        pub no_speech_thold: f32,
        pub greedy: Greedy,
        pub beam_search: BeamSearch,
        pub new_segment_callback: *const c_void,
        pub new_segment_callback_user_data: *mut c_void,
        pub progress_callback: *const c_void,
        pub progress_callback_user_data: *mut c_void,
        pub encoder_begin_callback: *const c_void,
        pub encoder_begin_callback_user_data: *mut c_void,
        pub abort_callback: *const c_void, // ggml_abort_callback
        pub abort_callback_user_data: *mut c_void,
        pub logits_filter_callback: *const c_void,
        pub logits_filter_callback_user_data: *mut c_void,
        pub grammar_rules: *const c_void, // const whisper_grammar_element **
        pub n_grammar_rules: usize,
        pub i_start_rule: usize,
        pub grammar_penalty: f32,
        pub vad: bool,
        pub vad_model_path: *const c_char,
        pub vad_params: WhisperVadParams,
    }

    #[repr(C)]
    pub struct Greedy {
        pub best_of: c_int,
    }

    #[repr(C)]
    pub struct BeamSearch {
        pub beam_size: c_int,
        pub patience: f32,
    }

    // Layout locks for whisper.cpp 1.9.5 (x86_64 C ABI; probed with a C
    // program against the vendored whisper.h). A mismatch fails the
    // build — re-probe and update deliberately on a version bump.
    const _: () = assert!(std::mem::size_of::<WhisperContextParams>() == 48);
    const _: () = assert!(std::mem::offset_of!(WhisperContextParams, dtw_aheads) == 24);
    const _: () = assert!(std::mem::offset_of!(WhisperContextParams, dtw_mem_size) == 40);
    const _: () = assert!(std::mem::size_of::<WhisperVadParams>() == 24);
    const _: () = assert!(std::mem::size_of::<WhisperFullParams>() == 304);
    const _: () = assert!(std::mem::offset_of!(WhisperFullParams, language) == 104);
    const _: () = assert!(std::mem::offset_of!(WhisperFullParams, temperature) == 116);
    const _: () = assert!(std::mem::offset_of!(WhisperFullParams, new_segment_callback) == 160);
    const _: () = assert!(std::mem::offset_of!(WhisperFullParams, vad_params) == 280);

    extern "C" {
        pub fn whisper_context_default_params() -> WhisperContextParams;
        pub fn whisper_init_from_file_with_params(
            path_model: *const c_char,
            params: WhisperContextParams,
        ) -> *mut WhisperContext;
        pub fn whisper_free(ctx: *mut WhisperContext);
        pub fn whisper_full_default_params(strategy: c_int) -> WhisperFullParams;
        pub fn whisper_full(
            ctx: *mut WhisperContext,
            params: WhisperFullParams,
            samples: *const f32,
            n_samples: c_int,
        ) -> c_int;
        pub fn whisper_full_n_segments(ctx: *mut WhisperContext) -> c_int;
        pub fn whisper_is_multilingual(ctx: *mut WhisperContext) -> c_int;
        pub fn whisper_full_lang_id(ctx: *mut WhisperContext) -> c_int;
        pub fn whisper_lang_str(id: c_int) -> *const c_char;
        pub fn whisper_lang_id(lang: *const c_char) -> c_int;
        pub fn whisper_lang_max_id() -> c_int;
        pub fn whisper_full_get_segment_text(
            ctx: *mut WhisperContext,
            i_segment: c_int,
        ) -> *const c_char;
        pub fn whisper_full_get_segment_t0(ctx: *mut WhisperContext, i_segment: c_int) -> i64;
        pub fn whisper_full_get_segment_t1(ctx: *mut WhisperContext, i_segment: c_int) -> i64;
        pub fn whisper_full_n_tokens(ctx: *mut WhisperContext, i_segment: c_int) -> c_int;
        pub fn whisper_full_get_token_text(
            ctx: *mut WhisperContext,
            i_segment: c_int,
            i_token: c_int,
        ) -> *const c_char;
        pub fn whisper_full_get_token_t0(
            ctx: *mut WhisperContext,
            i_segment: c_int,
            i_token: c_int,
        ) -> i64;
        pub fn whisper_full_get_token_t1(
            ctx: *mut WhisperContext,
            i_segment: c_int,
            i_token: c_int,
        ) -> i64;
        pub fn whisper_log_set(
            callback: Option<extern "C" fn(c_int, *const c_char, *mut c_void)>,
            user_data: *mut c_void,
        );
        pub fn ggml_log_set(
            callback: Option<extern "C" fn(c_int, *const c_char, *mut c_void)>,
            user_data: *mut c_void,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_unknown_handle_is_not_found() {
        assert_eq!(free_context(987_654_321).unwrap_err().0, ERR_NOT_FOUND);
        assert!(matches!(lookup(987_654_321), Err((ERR_NOT_FOUND, _))));
    }

    #[test]
    fn missing_model_file_is_not_found_on_every_build() {
        let err = create_context("definitely/not/a/model.bin").unwrap_err();
        assert_eq!(err.0, ERR_NOT_FOUND);
    }

    #[test]
    fn language_syntax_is_validated_before_handle_lookup() {
        let opts = DecodeOptions::default();
        // Bad syntax beats the (also bad) handle: argument errors first.
        for bad in ["EN", "e", "english", "e n", "deutsch!!", "xx yy"] {
            let err = transcribe(12_345, &[], 0, Some(bad), &opts).unwrap_err();
            assert_eq!(err.0, ERR_INVALID_ARG, "lang={bad}: {}", err.1);
            assert!(err.1.contains("language code"), "{}", err.1);
        }
        // Auto-detect spellings pass validation and fail on the handle.
        for auto in [None, Some(""), Some("auto")] {
            let err = transcribe(12_345, &[], 0, auto, &opts).unwrap_err();
            assert_eq!(err.0, ERR_NOT_FOUND, "lang={auto:?}");
        }
        // A syntactically valid code also reaches the handle lookup.
        let err = transcribe(12_345, &[], 0, Some("en"), &opts).unwrap_err();
        assert_eq!(err.0, ERR_NOT_FOUND);
    }

    #[test]
    fn decode_options_reject_impossible_knobs() {
        // beam/finite checks live in run(), which engine-absent builds
        // never reach; the shared validation surface is exercised by
        // the ffi option-struct tests instead. Keep defaults stable.
        let d = DecodeOptions::default();
        assert_eq!(d.beam_size, 0);
        assert!(!d.translate());
        assert!(!d.word_times());
        assert!(d.temperature.is_none());
    }

    /// DTW preset selection: the usual ggml naming (most specific
    /// first) maps to whisper's curated tables; anything else gets the
    /// model-agnostic top-most-layer fallback — never NONE, which
    /// whisper_init rejects.
    #[test]
    #[cfg(ws_engine)]
    fn dtw_preset_selection() {
        assert_eq!(dtw_preset_for("vendor/ggml-tiny.en.bin").0, aheads::TINY_EN);
        assert_eq!(dtw_preset_for("C:/models/GGML-TINY.BIN").0, aheads::TINY);
        assert_eq!(dtw_preset_for("ggml-base.bin").0, aheads::BASE);
        assert_eq!(dtw_preset_for("ggml-small.en.bin").0, aheads::SMALL_EN);
        assert_eq!(
            dtw_preset_for("ggml-large-v3-turbo.bin").0,
            aheads::LARGE_V3_TURBO
        );
        assert_eq!(dtw_preset_for("renamed-model.bin").0, aheads::N_TOP_MOST);
        let (preset, n_top) = dtw_preset_for("renamed-model.bin");
        assert_eq!((preset, n_top), (aheads::N_TOP_MOST, 1));
        // Never the rejected default.
        for name in ["a-tiny.bin", "x.bin", "large.bin"] {
            assert_ne!(dtw_preset_for(name).0, aheads::NONE, "{name}");
        }
    }

    /// Engine logging is strictly opt-in: without WHISPER_LOG nothing
    /// from whisper.cpp/ggml reaches stderr (their defaults print INFO
    /// chatter, which must not leak into host apps or CLI stdout runs).
    #[test]
    #[cfg(ws_engine)]
    fn engine_logging_is_opt_in() {
        assert_eq!(logging::min_level(None), i32::MAX);
        assert_eq!(logging::min_level(Some("")), i32::MAX);
        assert_eq!(logging::min_level(Some("0")), i32::MAX);
        assert_eq!(logging::min_level(Some("off")), i32::MAX);
        assert_eq!(logging::min_level(Some("1")), 3, "warn+error");
        assert_eq!(logging::min_level(Some("2")), 2, "+ info");
        // Idempotent install (Once): calling again is a no-op.
        logging::install();
        logging::install();
    }
}
