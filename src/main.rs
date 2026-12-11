use std::process::ExitCode;
use whisper::{
    audio, engine,
    engine::{ContextOptions, DecodeOptions},
    transcript_json, CResult, ERR_INVALID_ARG, FLAG_NO_SEGMENTS, FLAG_TRANSLATE, FLAG_WORD_TIMES,
    VERSION,
};

const HELP: &str =
    "Usage: whisper transcribe --model MODEL (--wav FILE | --pcm FILE) [--language CODE]\n\
       [--translate] [--no-segments] [--word-times] [--dtw]\n\
       [--beam-size N] [--temperature F] [--temperature-inc F]\n\
       [--no-speech-thold F] [--logprob-thold F] [--entropy-thold F]\n\
\n\
--wav: PCM (8/16/24/32-bit) or IEEE-float WAV, any channels and rate\n\
       (mixed and resampled to 16 kHz mono). --pcm: raw little-endian\n\
       f32 mono 16 kHz samples; FILE may be \"-\" for standard input.\n\
\n\
Runs offline and writes one JSON transcript to standard output.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, message)) => {
            eprintln!("whisper: {message}");
            ExitCode::from(code as u8)
        }
    }
}

fn invalid(message: impl Into<String>) -> (i32, String) {
    (ERR_INVALID_ARG, message.into())
}

/// Parse a flag value as a number (and, for floats, require it to be
/// finite) before any model or file is touched.
fn parse_num<T: std::str::FromStr>(value: &str, flag: &str) -> CResult<T> {
    value
        .parse::<T>()
        .map_err(|_| invalid(format!("{flag} requires a number, got '{value}'")))
}

fn parse_finite(value: &str, flag: &str) -> CResult<f32> {
    let v: f32 = parse_num(value, flag)?;
    if !v.is_finite() {
        return Err(invalid(format!("{flag} must be a finite number")));
    }
    Ok(v)
}

/// Read a raw little-endian f32 mono 16 kHz PCM file (`-` = stdin)
/// with the same byte/sample limits as the WAV path. The format is
/// fixed and documented — never guessed.
fn read_pcm(path: &str) -> CResult<Vec<f32>> {
    const LIMIT: u64 = audio::MAX_SAMPLES_16K as u64 * 4;
    let bytes = if path == "-" {
        use std::io::Read;
        let mut v = Vec::new();
        std::io::stdin()
            .lock()
            .take(LIMIT + 1)
            .read_to_end(&mut v)
            .map_err(|e| (whisper::ERR_PLATFORM, format!("cannot read stdin: {e}")))?;
        if v.len() as u64 > LIMIT {
            return Err(invalid(format!(
                "standard input exceeds the {}-byte limit (WS_MAX_INPUT_BYTES)",
                audio::MAX_INPUT_BYTES
            )));
        }
        v
    } else {
        let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => {
                (whisper::ERR_NOT_FOUND, format!("cannot read '{path}': {e}"))
            }
            std::io::ErrorKind::PermissionDenied => (
                whisper::ERR_ACCESS_DENIED,
                format!("cannot read '{path}': {e}"),
            ),
            _ => (whisper::ERR_PLATFORM, format!("cannot read '{path}': {e}")),
        })?;
        if !meta.is_file() {
            return Err(invalid(format!("'{path}' is not a regular file")));
        }
        if meta.len() > audio::MAX_INPUT_BYTES {
            return Err(invalid(format!(
                "input is {} bytes; exceeds the {}-byte limit (WS_MAX_INPUT_BYTES)",
                meta.len(),
                audio::MAX_INPUT_BYTES
            )));
        }
        std::fs::read(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => {
                (whisper::ERR_NOT_FOUND, format!("cannot read '{path}': {e}"))
            }
            std::io::ErrorKind::PermissionDenied => (
                whisper::ERR_ACCESS_DENIED,
                format!("cannot read '{path}': {e}"),
            ),
            _ => (whisper::ERR_PLATFORM, format!("cannot read '{path}': {e}")),
        })?
    };
    if bytes.len() % 4 != 0 {
        return Err(invalid(format!(
            "raw PCM length {} bytes is not a whole number of 32-bit float samples",
            bytes.len()
        )));
    }
    let n = bytes.len() / 4;
    if n > audio::MAX_SAMPLES_16K {
        return Err(invalid(format!(
            "raw PCM is {n} samples; exceeds the {} sample limit (WS_MAX_SAMPLES_16K)",
            audio::MAX_SAMPLES_16K
        )));
    }
    let mut out = Vec::with_capacity(n);
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        let s = f32::from_le_bytes(chunk.try_into().unwrap());
        if !s.is_finite() {
            return Err(invalid(format!(
                "raw PCM sample at index {i} is not finite (NaN or infinity)"
            )));
        }
        out.push(s);
    }
    Ok(out)
}

fn run() -> CResult<()> {
    let mut args = std::env::args_os().skip(1);
    let command = args.next().unwrap_or_else(|| "--help".into());
    if command == "--help" || command == "-h" || command == "help" {
        println!("{HELP}");
        return Ok(());
    }
    if command == "--version" {
        println!("whisper {VERSION}");
        return Ok(());
    }
    if command != "transcribe" {
        return Err(invalid(HELP));
    }

    let (mut model, mut wav, mut pcm, mut language) = (None, None, None, None);
    let (mut translate, mut include_segments, mut word_times, mut dtw) =
        (false, true, false, false);
    let (mut beam_size, mut temperature, mut temperature_inc) = (None, None, None);
    let (mut no_speech, mut logprob, mut entropy) = (None, None, None);
    while let Some(flag) = args.next() {
        let option = flag
            .to_str()
            .ok_or_else(|| invalid("option must be valid UTF-8"))?;
        let value = match option {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--translate" => {
                translate = true;
                continue;
            }
            "--no-segments" => {
                include_segments = false;
                continue;
            }
            "--word-times" => {
                word_times = true;
                continue;
            }
            "--dtw" => {
                dtw = true;
                continue;
            }
            "--model" => &mut model,
            "--wav" => &mut wav,
            "--pcm" => &mut pcm,
            "--language" => &mut language,
            "--beam-size" => {
                // Handled below with the other numeric options.
                let v = args
                    .next()
                    .and_then(|arg| arg.into_string().ok())
                    .filter(|arg| !arg.is_empty() && !arg.starts_with("--"))
                    .ok_or_else(|| invalid("--beam-size requires a value"))?;
                let n: u32 = parse_num(&v, "--beam-size")?;
                if n > engine::MAX_BEAM_SIZE {
                    return Err(invalid(format!(
                        "--beam-size must be 0..={}, got {n}",
                        engine::MAX_BEAM_SIZE
                    )));
                }
                if beam_size.is_some() {
                    return Err(invalid("--beam-size must not be repeated"));
                }
                beam_size = Some(n);
                continue;
            }
            "--temperature" | "--temperature-inc" | "--no-speech-thold" | "--logprob-thold"
            | "--entropy-thold" => {
                let v = args
                    .next()
                    .and_then(|arg| arg.into_string().ok())
                    .filter(|arg| !arg.is_empty() && !arg.starts_with("--"))
                    .ok_or_else(|| invalid(format!("{option} requires a value")))?;
                let n = parse_finite(&v, option)?;
                if option == "--no-speech-thold" && !(0.0..=1.0).contains(&n) {
                    return Err(invalid(format!(
                        "--no-speech-thold must be within 0..=1, got {n}"
                    )));
                }
                if option == "--temperature-inc" && !(0.0..=1.0).contains(&n) {
                    return Err(invalid(format!(
                        "--temperature-inc must be within 0..=1, got {n}"
                    )));
                }
                let slot = match option {
                    "--temperature" => &mut temperature,
                    "--temperature-inc" => &mut temperature_inc,
                    "--no-speech-thold" => &mut no_speech,
                    "--logprob-thold" => &mut logprob,
                    _ => &mut entropy,
                };
                if slot.is_some() {
                    return Err(invalid(format!("{option} must not be repeated")));
                }
                *slot = Some(n);
                continue;
            }
            _ => return Err(invalid(format!("unknown option: {option}"))),
        };
        if value.is_some() {
            return Err(invalid(format!("{option} must not be repeated")));
        }
        *value = Some(
            args.next()
                .and_then(|arg| arg.into_string().ok())
                .filter(|arg| !arg.is_empty() && !arg.starts_with("--"))
                .ok_or_else(|| invalid(format!("{option} requires a value")))?,
        );
    }

    let model = model.ok_or_else(|| invalid("--model is required"))?;
    match (wav.is_some(), pcm.is_some()) {
        (true, true) => {
            return Err(invalid(
                "--wav and --pcm are mutually exclusive; pass exactly one",
            ));
        }
        (false, false) => {
            return Err(invalid("one of --wav or --pcm is required"));
        }
        _ => {}
    }

    let mut flags = 0u32;
    if translate {
        flags |= FLAG_TRANSLATE;
    }
    if !include_segments {
        flags |= FLAG_NO_SEGMENTS;
    }
    if word_times {
        flags |= FLAG_WORD_TIMES;
    }
    let opts = DecodeOptions {
        flags,
        beam_size: beam_size.unwrap_or(0),
        temperature,
        temperature_inc,
        no_speech_thold: no_speech,
        logprob_thold: logprob,
        entropy_thold: entropy,
    };
    let ctx_opts = ContextOptions { dtw };

    // Validate the language before loading the model so a typo fails
    // fast with the documented exit code on every build.
    engine::validate_language(language.as_deref())?;

    let handle = engine::create_context_with(&model, &ctx_opts)?;
    let result = if let Some(path) = wav.as_deref() {
        audio::load_for_whisper(path).and_then(|(samples, duration)| {
            engine::transcribe(handle, &samples, duration, language.as_deref(), &opts)
        })
    } else {
        // --pcm: the raw buffer is already mono 16 kHz f32. Read errors
        // must not skip the context free below, so no `?` here.
        match read_pcm(pcm.as_deref().unwrap()) {
            Ok(samples) => {
                let duration = samples.len() as u64 * 1000 / audio::WHISPER_SAMPLE_RATE as u64;
                engine::transcribe(handle, &samples, duration, language.as_deref(), &opts)
            }
            Err(e) => Err(e),
        }
    };
    let cleanup = engine::free_context(handle);
    let transcript = result?;
    cleanup?;
    println!("{}", transcript_json(&transcript, include_segments));
    Ok(())
}
