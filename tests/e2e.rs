//! End-to-end transcription proof — the real engine, the real model,
//! real speech. Two layers:
//!
//! 1. The original `#[ignore]`d JFK proof, run explicitly:
//!
//!    ```text
//!    WS_E2E=1 WS_MODEL=vendor/ggml-tiny.en.bin \
//!    WS_SAMPLE=vendor/src-whisper/samples/jfk.wav \
//!    cargo test --test e2e -- --ignored --nocapture
//!    ```
//!
//! 2. The v0.2 contract tests below (PCM parity, word times, beam /
//!    temperature / no-speech knobs, DTW, Unicode paths, lifecycle,
//!    resample detours, CLI PCM route). They run automatically when
//!    WS_MODEL + WS_SAMPLE are set (the engine CI job) and skip with a
//!    note otherwise, so a fresh engine-absent checkout stays green.
//!
//! The model is the pinned test fixture from pins.txt (downloaded by
//! fetch.sh --source --model); the sample is the JFK clip that ships
//! in the whisper.cpp tree. The assertion is the famous line every
//! Whisper user knows: "And so, my fellow Americans: ask not what your
//! country can do for you — ask what you can do for your country."

mod common;

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{assert_transcript_shape, fixture, parse, strip_ws};
use whisper::audio::{read_wav_file, resample_sinc, WHISPER_SAMPLE_RATE};
use whisper::ffi::{
    ws_context_create, ws_context_create_ex, ws_context_free, ws_free_string, ws_last_error,
    ws_last_error_code, ws_transcribe_options_init, ws_transcribe_pcm, ws_transcribe_wav,
    ws_transcribe_wav_ex, WsContextOptions, WsTranscribeOptions,
};
use whisper::{FLAG_NO_SEGMENTS, FLAG_WORD_TIMES};

/// Both fixtures present? (Set in the engine CI job.)
fn fixtures() -> Option<(String, String)> {
    match (std::env::var("WS_MODEL"), std::env::var("WS_SAMPLE")) {
        (Ok(m), Ok(s)) if Path::new(&m).is_file() && Path::new(&s).is_file() => Some((m, s)),
        _ => {
            eprintln!("WS_MODEL/WS_SAMPLE not set — skipping engine contract test");
            None
        }
    }
}

fn cs(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn take(p: *mut c_char) -> String {
    assert!(!p.is_null(), "transcription returned null");
    let s = unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string();
    ws_free_string(p);
    s
}

fn last_err() -> String {
    unsafe { CStr::from_ptr(ws_last_error()) }
        .to_str()
        .unwrap()
        .to_string()
}

/// One temp path per test process.
fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ws-e2e-{}-{name}", std::process::id()))
}

/// Wrap mono f32 samples as a PCM16 WAV file.
fn write_wav_pcm16(path: &Path, rate: u32, samples: &[f32]) {
    let mut v = Vec::with_capacity(44 + samples.len() * 2);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&((36 + samples.len() * 2) as u32).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&rate.to_le_bytes());
    v.extend_from_slice(&(rate * 2).to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&((samples.len() * 2) as u32).to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0) as i16;
        v.extend_from_slice(&q.to_le_bytes());
    }
    std::fs::write(path, v).unwrap();
}

fn default_opts() -> WsTranscribeOptions {
    let mut o = std::mem::MaybeUninit::<WsTranscribeOptions>::zeroed();
    unsafe {
        ws_transcribe_options_init(o.as_mut_ptr());
        o.assume_init()
    }
}

#[test]
#[ignore = "needs the whisper engine + pinned model/sample (WS_E2E, WS_MODEL, WS_SAMPLE)"]
fn jfk_transcription() {
    assert_eq!(
        std::env::var("WS_E2E").as_deref(),
        Ok("1"),
        "set WS_E2E=1 to run the e2e transcription proof"
    );
    let model = fixture("WS_MODEL");
    let sample = fixture("WS_SAMPLE");

    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0, "context creation failed for {model}");

    // Full JSON, auto-detected language. Note: the tiny.en model is
    // English-only, and raw whisper.cpp auto-detection on this clip
    // misreports it ("sq" — verified with a pure-C call against the
    // pinned engine). The DLL reports "en" for non-multilingual
    // models via whisper_is_multilingual, which is what we assert.
    let json = take(ws_transcribe_wav(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        0,
    ));
    println!("transcript JSON: {json}");
    let v = parse(&json).expect("CLI/C output must be structurally valid JSON");
    assert_transcript_shape(&v);
    let lower = json.to_lowercase();
    assert!(
        lower.contains("fellow americans"),
        "expected the JFK line in the transcript, got: {json}"
    );
    assert_eq!(v.get("language").unwrap().as_str(), Some("en"));
    assert_eq!(v.get("duration_ms").unwrap().as_u64(), Some(11_000));
    // Default schema never carries word times.
    assert!(!json.contains("\"words\""), "{json}");

    // NO_SEGMENTS flag drops the array but keeps the text.
    let json2 = take(ws_transcribe_wav(
        ctx,
        cs(&sample).as_ptr(),
        cs("en").as_ptr(),
        FLAG_NO_SEGMENTS,
    ));
    let v2 = parse(&json2).unwrap();
    assert_eq!(
        v2.keys(),
        vec!["text", "language", "duration_ms"],
        "NO_SEGMENTS must omit the key entirely: {json2}"
    );
    assert!(json2.to_lowercase().contains("fellow americans"), "{json2}");
    assert_eq!(v2.get("language").unwrap().as_str(), Some("en"));

    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
    // The handle is gone now.
    assert_eq!(ws_context_free(ctx), whisper::ERR_NOT_FOUND);
}

#[test]
#[ignore = "needs the whisper engine + pinned model/sample (WS_E2E, WS_MODEL, WS_SAMPLE)"]
fn jfk_command_line_transcription() {
    assert_eq!(std::env::var("WS_E2E").as_deref(), Ok("1"));
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args([
            "transcribe",
            "--model",
            &fixture("WS_MODEL"),
            "--wav",
            &fixture("WS_SAMPLE"),
            "--no-segments",
        ])
        .output()
        .expect("launch CLI");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json = String::from_utf8(output.stdout).unwrap();
    assert_eq!(json.lines().count(), 1, "exactly one JSON line: {json}");
    let v = parse(&json).expect("structural JSON parse");
    assert_eq!(
        v.keys(),
        vec!["text", "language", "duration_ms"],
        "schema: {json}"
    );
    assert!(json.to_lowercase().contains("fellow americans"), "{json}");
}

/// v0.2 contract tests — run whenever WS_MODEL + WS_SAMPLE exist
/// (the engine CI job); skip elsewhere.

#[test]
fn pcm_route_parity_with_wav() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let wav = read_wav_file(&sample).unwrap();
    assert_eq!(wav.sample_rate, WHISPER_SAMPLE_RATE);
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);

    let json_wav = take(ws_transcribe_wav(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        0,
    ));
    let json_pcm = take(ws_transcribe_pcm(
        ctx,
        wav.samples.as_ptr(),
        wav.samples.len() as u64,
        std::ptr::null(),
        0,
    ));
    // Same samples, same engine, same flags: byte-for-byte parity.
    assert_eq!(
        json_wav, json_pcm,
        "PCM route must produce the identical transcript as the WAV route"
    );
    let v = parse(&json_pcm).unwrap();
    assert_transcript_shape(&v);
    assert!(json_pcm.to_lowercase().contains("fellow americans"));

    // Flag parity too: NO_SEGMENTS on the PCM route.
    let pcm_ns = take(ws_transcribe_pcm(
        ctx,
        wav.samples.as_ptr(),
        wav.samples.len() as u64,
        std::ptr::null(),
        FLAG_NO_SEGMENTS,
    ));
    let v = parse(&pcm_ns).unwrap();
    assert_eq!(v.keys(), vec!["text", "language", "duration_ms"]);

    // Forced-language parity.
    let pcm_en = take(ws_transcribe_pcm(
        ctx,
        wav.samples.as_ptr(),
        wav.samples.len() as u64,
        cs("en").as_ptr(),
        0,
    ));
    assert_eq!(
        parse(&pcm_en).unwrap().get("language").unwrap().as_str(),
        Some("en")
    );

    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
}

#[test]
fn word_times_are_real_words_inside_segments() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);

    let mut o = default_opts();
    o.flags = FLAG_WORD_TIMES;
    let json = take(ws_transcribe_wav_ex(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        &o,
    ));
    println!("word-times JSON: {json}");
    let v = parse(&json).expect("structurally valid JSON");
    assert_transcript_shape(&v);

    let segs = v.get("segments").unwrap().as_arr().unwrap();
    let mut total_words = 0usize;
    let mut first_start = u64::MAX;
    let mut last_end = 0u64;
    for (i, s) in segs.iter().enumerate() {
        let words = s
            .get("words")
            .unwrap_or_else(|| panic!("segment {i} must carry words when requested"))
            .as_arr()
            .unwrap();
        let text = s.get("text").unwrap().as_str().unwrap();
        if text.trim().is_empty() {
            continue;
        }
        assert!(!words.is_empty(), "segment {i} text but no words");
        // Word grouping is real: joining the words reproduces the
        // segment text once whitespace is ignored — this fails if
        // tokens are emitted ungrouped or specials leak in.
        let joined: String = words
            .iter()
            .map(|w| w.get("word").unwrap().as_str().unwrap())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            strip_ws(&joined),
            strip_ws(text),
            "segment {i}: words do not reconstruct the text"
        );
        total_words += words.len();
        let ws = words
            .first()
            .unwrap()
            .get("start_ms")
            .unwrap()
            .as_u64()
            .unwrap();
        let we = words
            .last()
            .unwrap()
            .get("end_ms")
            .unwrap()
            .as_u64()
            .unwrap();
        first_start = first_start.min(ws);
        last_end = last_end.max(we);
        // Word times are NOT segment times: at least one word must
        // start strictly after the segment start, and word spans must
        // not all equal the segment span.
        let seg_start = s.get("start_ms").unwrap().as_u64().unwrap();
        if words.len() > 1 {
            assert!(
                words[1].get("start_ms").unwrap().as_u64().unwrap() > seg_start,
                "segment {i}: second word starts at the segment boundary?"
            );
        }
    }
    // The JFK clip has plenty of words (~28).
    assert!(total_words >= 15, "only {total_words} words grouped");
    assert!(first_start <= last_end);

    // Without the flag: no words anywhere.
    let json2 = take(ws_transcribe_wav(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        0,
    ));
    assert!(!json2.contains("\"words\""), "{json2}");

    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
}

#[test]
fn beam_temperature_and_no_speech_options() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);

    // Explicit whisper defaults (what ws_transcribe_options_init fills).
    let mut o = default_opts();
    let json = take(ws_transcribe_wav_ex(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        &o,
    ));
    assert!(json.to_lowercase().contains("fellow americans"), "{json}");

    // Beam search instead of greedy.
    o.beam_size = 5;
    let json = take(ws_transcribe_wav_ex(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        &o,
    ));
    let v = parse(&json).unwrap();
    assert_transcript_shape(&v);
    assert!(
        json.to_lowercase().contains("fellow americans"),
        "beam: {json}"
    );

    // Temperature fallback enabled from a higher start.
    o.beam_size = 0;
    o.temperature = 0.6;
    o.temperature_inc = 0.2;
    let json = take(ws_transcribe_wav_ex(
        ctx,
        cs(&sample).as_ptr(),
        std::ptr::null(),
        &o,
    ));
    assert!(
        json.to_lowercase().contains("fellow americans"),
        "temp: {json}"
    );

    // Invalid knobs are rejected by the engine, not silently ignored.
    o.temperature = f32::NAN;
    assert!(ws_transcribe_wav_ex(ctx, cs(&sample).as_ptr(), std::ptr::null(), &o).is_null());
    assert_eq!(ws_last_error_code(), whisper::ERR_INVALID_ARG);
    assert!(last_err().contains("finite"), "{}", last_err());

    o = default_opts();
    o.no_speech_thold = 2.0;
    assert!(ws_transcribe_wav_ex(ctx, cs(&sample).as_ptr(), std::ptr::null(), &o).is_null());
    assert_eq!(ws_last_error_code(), whisper::ERR_INVALID_ARG);
    assert!(last_err().contains("0..=1"), "{}", last_err());

    o.beam_size = 99;
    assert!(ws_transcribe_wav_ex(ctx, cs(&sample).as_ptr(), std::ptr::null(), &o).is_null());
    assert_eq!(ws_last_error_code(), whisper::ERR_INVALID_ARG);

    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
}

#[test]
fn english_only_model_rejects_other_forced_languages() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);
    // The pinned fixture is tiny.en (English-only): forcing another
    // language must be a clear error, not silent English output.
    assert!(ws_transcribe_wav(ctx, cs(&sample).as_ptr(), cs("de").as_ptr(), 0).is_null());
    assert_eq!(ws_last_error_code(), whisper::ERR_INVALID_ARG);
    assert!(last_err().contains("English-only"), "{}", last_err());
    // Unknown codes are rejected against whisper's own table.
    assert!(ws_transcribe_wav(ctx, cs(&sample).as_ptr(), cs("zz").as_ptr(), 0).is_null());
    assert_eq!(ws_last_error_code(), whisper::ERR_INVALID_ARG);
    assert!(last_err().contains("unknown language"), "{}", last_err());
    // "en" still works.
    let json = take(ws_transcribe_wav(
        ctx,
        cs(&sample).as_ptr(),
        cs("en").as_ptr(),
        0,
    ));
    assert!(json.to_lowercase().contains("fellow americans"));
    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
}

#[test]
fn dtw_context_option_yields_word_times_too() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let mut co = std::mem::MaybeUninit::<WsContextOptions>::zeroed();
    whisper::ffi::ws_context_options_init(co.as_mut_ptr());
    let mut co = unsafe { co.assume_init() };
    co.flags = whisper::ffi::CTX_FLAG_DTW;
    let ctx = ws_context_create_ex(cs(&model).as_ptr(), &co);
    assert!(
        ctx != 0,
        "DTW context creation failed: {}",
        unsafe { CStr::from_ptr(ws_last_error()) }.to_string_lossy()
    );
    {
        // DTW on its own (no word times) still transcribes.
        let json = take(ws_transcribe_wav(
            ctx,
            cs(&sample).as_ptr(),
            std::ptr::null(),
            0,
        ));
        assert!(json.to_lowercase().contains("fellow americans"), "{json}");
        assert!(!json.contains("\"words\""), "{json}");

        // DTW + word times: words come from the DTW alignment pass.
        let mut o = default_opts();
        o.flags = FLAG_WORD_TIMES;
        let json = take(ws_transcribe_wav_ex(
            ctx,
            cs(&sample).as_ptr(),
            std::ptr::null(),
            &o,
        ));
        println!("DTW word-times JSON: {json}");
        let v = parse(&json).expect("structurally valid JSON");
        assert_transcript_shape(&v);
        let segs = v.get("segments").unwrap().as_arr().unwrap();
        let words: usize = segs
            .iter()
            .filter_map(|s| s.get("words"))
            .map(|w| w.as_arr().map(|a| a.len()).unwrap_or(0))
            .sum();
        assert!(words >= 15, "DTW produced only {words} words");
        assert_eq!(ws_context_free(ctx), whisper::WS_OK);
    }
}

#[test]
fn windows_style_paths_with_spaces_and_non_ascii() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let dir = tmp("unicode dir");
    std::fs::create_dir_all(&dir).unwrap();
    let model2 = dir.join("my model файл.bin");
    let sample2 = dir.join("my recording (1) — clip.wav");
    std::fs::copy(&model, &model2).unwrap();
    std::fs::copy(&sample, &sample2).unwrap();

    let ctx = ws_context_create(cs(model2.to_str().unwrap()).as_ptr());
    assert!(
        ctx != 0,
        "model load from a non-ASCII path failed: {}",
        unsafe { CStr::from_ptr(ws_last_error()) }.to_string_lossy()
    );
    let json = take(ws_transcribe_wav(
        ctx,
        cs(sample2.to_str().unwrap()).as_ptr(),
        std::ptr::null(),
        0,
    ));
    assert!(json.to_lowercase().contains("fellow americans"), "{json}");
    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lifecycle_repeated_shared_and_free_during_flight() {
    let Some((model, sample)) = fixtures() else {
        return;
    };

    // Repeated load / use / free on one process.
    for i in 0..2 {
        let ctx = ws_context_create(cs(&model).as_ptr());
        assert!(ctx != 0, "iteration {i}");
        let json = take(ws_transcribe_wav(
            ctx,
            cs(&sample).as_ptr(),
            std::ptr::null(),
            0,
        ));
        assert!(json.to_lowercase().contains("fellow americans"));
        assert_eq!(ws_context_free(ctx), whisper::WS_OK);
        assert_eq!(ws_context_free(ctx), whisper::ERR_NOT_FOUND);
    }

    // Two threads sharing ONE handle: serialized, both succeed.
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);
    let sample = Arc::new(cs(&sample));
    let handles: Vec<_> = (0..2)
        .map(|_| {
            let sample = Arc::clone(&sample);
            std::thread::spawn(move || {
                let p = ws_transcribe_wav(ctx, sample.as_ptr(), std::ptr::null(), 0);
                assert!(!p.is_null(), "shared-handle transcribe failed");
                take(p)
            })
        })
        .collect();
    for h in handles {
        let json = h.join().unwrap();
        assert!(json.to_lowercase().contains("fellow americans"));
    }
    assert_eq!(ws_context_free(ctx), whisper::WS_OK);

    // Free while a transcription is already running on another
    // thread: the free returns OK, the in-flight call still finishes,
    // and the handle stays dead afterwards.
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);
    let sample2 = cs(&std::env::var("WS_SAMPLE").unwrap());
    let t = std::thread::spawn(move || {
        let p = ws_transcribe_wav(ctx, sample2.as_ptr(), std::ptr::null(), 0);
        assert!(!p.is_null(), "in-flight call must complete after free");
        take(p)
    });
    std::thread::sleep(std::time::Duration::from_millis(150));
    assert_eq!(ws_context_free(ctx), whisper::WS_OK, "free during flight");
    let json = t.join().unwrap();
    assert!(json.to_lowercase().contains("fellow americans"));
    assert_eq!(ws_context_free(ctx), whisper::ERR_NOT_FOUND);
}

#[test]
fn translate_flag_smoke_on_pinned_multilingual_fixture() {
    // Requires the hash-pinned multilingual fixture (ggml-tiny.bin,
    // pin in pins.txt) downloaded by the CI engine job. Without it,
    // skip — no translation claim is made.
    let Ok(multi) = std::env::var("WS_MODEL_MULTI") else {
        eprintln!("WS_MODEL_MULTI not set — skipping translate smoke");
        return;
    };
    if !Path::new(&multi).is_file() {
        eprintln!("WS_MODEL_MULTI not a file — skipping translate smoke");
        return;
    }
    let sample = fixture("WS_SAMPLE");
    let ctx = ws_context_create(cs(&multi).as_ptr());
    assert!(ctx != 0, "multilingual model failed to load");

    // --translate forces the English translation task. The JFK clip is
    // already English, so the honest assertion is: the translate path
    // runs end-to-end and still yields the known line in English.
    let json = take(ws_transcribe_wav(
        ctx,
        cs(&sample).as_ptr(),
        cs("en").as_ptr(),
        whisper::FLAG_TRANSLATE,
    ));
    println!("translate JSON: {json}");
    let v = parse(&json).expect("structurally valid JSON");
    assert_transcript_shape(&v);
    assert!(json.to_lowercase().contains("fellow americans"), "{json}");
    assert_eq!(v.get("language").unwrap().as_str(), Some("en"));

    // Auto-detection on the multilingual fixture: either a valid
    // language code is reported — or the run fails with a documented
    // code. A guessed or wrong language must never be printed.
    let det = ws_transcribe_wav(ctx, cs(&sample).as_ptr(), std::ptr::null(), 0);
    if det.is_null() {
        let code = ws_last_error_code();
        assert!(
            (1..=6).contains(&code),
            "undocumented detection code {code}"
        );
    } else {
        let s = take(det);
        let v = parse(&s).unwrap();
        let lang = v.get("language").unwrap().as_str().unwrap();
        assert!(
            lang.len() == 2 && lang.chars().all(|c| c.is_ascii_lowercase()),
            "bogus detected language: {lang}"
        );
        println!("detected language: {lang}");
    }

    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
}

#[test]
fn successful_cli_run_is_quiet_on_stderr() {
    // Opt-in logging contract: without WHISPER_LOG set, a successful
    // transcription prints nothing on stderr (whisper.cpp/ggml INFO
    // chatter is suppressed by the library's logger policy).
    let Some((model, sample)) = fixtures() else {
        return;
    };
    assert!(
        std::env::var("WHISPER_LOG").is_err(),
        "unset WHISPER_LOG for this test"
    );
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args([
            "transcribe",
            "--model",
            &model,
            "--wav",
            &sample,
            "--no-segments",
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(
        o.stderr.is_empty(),
        "stderr must stay quiet by default, got: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(!o.stdout.is_empty(), "JSON goes to stdout");
}

#[test]
fn truncated_model_fails_cleanly_without_crashing() {
    let Some((model, _)) = fixtures() else {
        return;
    };
    let bad = tmp("truncated-model.bin");
    let bytes = std::fs::read(&model).unwrap();
    std::fs::write(&bad, &bytes[..bytes.len() / 3]).unwrap();
    let ctx = ws_context_create(cs(bad.to_str().unwrap()).as_ptr());
    // Truncated ggml: whisper may reject it outright or fail inside
    // init; either way the DLL must not crash and must not hand back
    // a usable context that later segfaults.
    if ctx == 0 {
        let code = ws_last_error_code();
        assert!(
            (1..=6).contains(&code),
            "truncated model must report a documented error code, got {code}"
        );
    } else {
        // A context came back — a transcription attempt must still
        // fail safely rather than crash.
        let p = ws_transcribe_wav(ctx, cs(&model).as_ptr(), std::ptr::null(), 0);
        if !p.is_null() {
            ws_free_string(p);
        }
        assert_eq!(ws_context_free(ctx), whisper::WS_OK);
    }
    let _ = std::fs::remove_file(&bad);
}

#[test]
fn fixed_speech_survives_44k_48k_and_8k_detours() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let wav = read_wav_file(&sample).unwrap();
    let ctx = ws_context_create(cs(&model).as_ptr());
    assert!(ctx != 0);
    for mid in [44_100u32, 48_000, 8_000] {
        let moved = resample_sinc(&wav.samples, WHISPER_SAMPLE_RATE, mid);
        let path = tmp(&format!("detour-{mid}.wav"));
        write_wav_pcm16(&path, mid, &moved);
        let json = take(ws_transcribe_wav(
            ctx,
            cs(path.to_str().unwrap()).as_ptr(),
            std::ptr::null(),
            0,
        ));
        // The line must survive the detour. At 8 kHz the band-limit
        // makes tiny.en drop the final "s" ("fellow America ask not…",
        // measured in CI) — the assertion is the JFK line itself, not
        // perfect spelling, at every intermediate rate.
        assert!(
            json.to_lowercase().contains("fellow america"),
            "detour via {mid} Hz lost the transcript: {json}"
        );
        let v = parse(&json).unwrap();
        assert_transcript_shape(&v);
        let _ = std::fs::remove_file(&path);
    }
    assert_eq!(ws_context_free(ctx), whisper::WS_OK);
}

#[test]
fn cli_pcm_file_and_stdin_routes() {
    let Some((model, sample)) = fixtures() else {
        return;
    };
    let wav = read_wav_file(&sample).unwrap();
    let pcm = tmp("route.pcm");
    let mut bytes = Vec::with_capacity(wav.samples.len() * 4);
    for &s in &wav.samples {
        bytes.extend_from_slice(&s.to_le_bytes()); // little-endian f32, documented
    }
    std::fs::write(&pcm, &bytes).unwrap();

    // File route: one JSON object, nothing else on stdout.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args([
            "transcribe",
            "--model",
            &model,
            "--pcm",
            pcm.to_str().unwrap(),
            "--no-segments",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8_lossy(&out.stdout).into_owned();
    assert_eq!(json.lines().count(), 1, "{json}");
    let v = parse(&json).unwrap();
    assert_eq!(v.keys(), vec!["text", "language", "duration_ms"]);
    assert!(json.to_lowercase().contains("fellow americans"), "{json}");

    // Same bytes through stdin (`--pcm -`): identical transcript.
    let out2 = std::process::Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args([
            "transcribe",
            "--model",
            &model,
            "--wav",
            &sample, // baseline for comparison
            "--no-segments",
        ])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let json2 = String::from_utf8_lossy(&out2.stdout).into_owned();
    assert_eq!(json, json2, "PCM file route must match the WAV route");

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args([
            "transcribe",
            "--model",
            &model,
            "--pcm",
            "-",
            "--no-segments",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
    let out3 = child.wait_with_output().unwrap();
    assert!(
        out3.status.success(),
        "{}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let json3 = String::from_utf8_lossy(&out3.stdout).into_owned();
    assert_eq!(json, json3, "stdin route must match the file route");

    // Malformed PCM: odd byte count, rejected with INVALID_ARG and an
    // explanation, no transcript.
    std::fs::write(&pcm, b"not floats").unwrap();
    let out4 = std::process::Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args([
            "transcribe",
            "--model",
            &model,
            "--pcm",
            pcm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out4.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(out4.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out4.stderr).contains("float"));

    let _ = std::fs::remove_file(&pcm);
}
