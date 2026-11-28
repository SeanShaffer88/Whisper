use std::process::ExitCode;
use whisper::{audio, engine, transcript_json, CResult, ERR_INVALID_ARG, VERSION};

const HELP: &str = "Usage: whisper transcribe --model MODEL --wav FILE [--language CODE] [--translate] [--no-segments]\n\nRuns offline and writes one JSON transcript to standard output.";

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

    let (mut model, mut wav, mut language) = (None, None, None);
    let (mut translate, mut include_segments) = (false, true);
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
            "--model" => &mut model,
            "--wav" => &mut wav,
            "--language" => &mut language,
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
    let wav = wav.ok_or_else(|| invalid("--wav is required"))?;
    let handle = engine::create_context(&model)?;
    let result = audio::load_for_whisper(&wav).and_then(|(samples, duration)| {
        engine::transcribe(handle, &samples, duration, language.as_deref(), translate)
    });
    let cleanup = engine::free_context(handle);
    let transcript = result?;
    cleanup?;
    println!("{}", transcript_json(&transcript, include_segments));
    Ok(())
}
