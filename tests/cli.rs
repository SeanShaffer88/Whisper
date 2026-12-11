use std::process::{Command, Output};

mod common;

fn whisper(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args(args)
        .output()
        .expect("launch CLI")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn help_and_version_do_not_need_the_model() {
    let help = whisper(&["--help"]);
    assert!(help.status.success());
    let text = String::from_utf8_lossy(&help.stdout);
    assert!(text.contains("transcribe --model"));
    // The new surface is documented in --help.
    assert!(text.contains("--word-times"), "{text}");
    assert!(text.contains("--beam-size"), "{text}");
    assert!(text.contains("--pcm"), "{text}");
    assert!(help.stderr.is_empty());
    let version = whisper(&["--version"]);
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8_lossy(&version.stdout).trim(),
        concat!("whisper ", env!("CARGO_PKG_VERSION"))
    );
    // Version agreement: the C ABI reports the same string.
    assert_eq!(
        whisper::VERSION,
        env!("CARGO_PKG_VERSION"),
        "src/lib.rs VERSION out of sync with Cargo.toml"
    );
}

#[test]
fn invalid_input_keeps_stdout_empty() {
    let missing = whisper(&["transcribe", "--model", "--wav", "sample.wav"]);
    assert_eq!(missing.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(missing.stdout.is_empty());
    assert!(stderr(&missing).contains("--model requires a value"));
    let absent = whisper(&[
        "transcribe",
        "--model",
        "this-is-not-a-model.bin",
        "--wav",
        "sample.wav",
    ]);
    assert_eq!(absent.status.code(), Some(whisper::ERR_NOT_FOUND));
    assert!(absent.stdout.is_empty());
}

#[test]
fn unknown_option_and_bad_numbers_fail_before_any_work() {
    // Unknown option.
    let o = whisper(&["transcribe", "--frobnicate"]);
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(o.stdout.is_empty());
    assert!(stderr(&o).contains("unknown option"), "{}", stderr(&o));

    // Missing input entirely.
    let o = whisper(&["transcribe", "--model", "m.bin"]);
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(stderr(&o).contains("--wav or --pcm"), "{}", stderr(&o));

    // Both inputs.
    let o = whisper(&[
        "transcribe",
        "--model",
        "m.bin",
        "--wav",
        "a.wav",
        "--pcm",
        "a.pcm",
    ]);
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(stderr(&o).contains("mutually exclusive"), "{}", stderr(&o));

    // Repeated option (v0.1 contract).
    let o = whisper(&["transcribe", "--model", "m.bin", "--model", "n.bin"]);
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(
        stderr(&o).contains("must not be repeated"),
        "{}",
        stderr(&o)
    );
}

#[test]
fn decoding_options_are_validated_before_model_loading() {
    // All of these must fail with INVALID_ARG even though the model
    // does not exist: option validation runs first.
    let base = [
        "transcribe",
        "--model",
        "definitely-missing.bin",
        "--wav",
        "missing.wav",
    ];

    let o = whisper(&[&base[..], &["--beam-size", "999"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(o.stdout.is_empty());
    assert!(stderr(&o).contains("--beam-size"), "{}", stderr(&o));

    let o = whisper(&[&base[..], &["--beam-size", "abc"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(stderr(&o).contains("number"), "{}", stderr(&o));

    let o = whisper(&[&base[..], &["--temperature", "NaN"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(stderr(&o).contains("finite"), "{}", stderr(&o));

    let o = whisper(&[&base[..], &["--temperature", "hot"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));

    let o = whisper(&[&base[..], &["--no-speech-thold", "1.5"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(stderr(&o).contains("0..=1"), "{}", stderr(&o));

    let o = whisper(&[&base[..], &["--temperature-inc", "-0.1"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));

    // Language syntax fails before the model load too.
    let o = whisper(&[&base[..], &["--language", "ENGLISH"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(stderr(&o).contains("language code"), "{}", stderr(&o));

    // --dtw alone is valid syntax: it reaches the model load, which
    // fails NOT_FOUND (the file check) on every build.
    let o = whisper(&[&base[..], &["--dtw"]].concat());
    assert_eq!(o.status.code(), Some(whisper::ERR_NOT_FOUND));
    assert!(o.stdout.is_empty());
}

#[test]
fn pcm_byte_validation_runs_after_the_model_check() {
    // Ordering contract: the model is loaded first (v0.1 behavior), so
    // without a model even a malformed --pcm file reports NOT_FOUND.
    // With WS_MODEL set (engine CI job) the model loads and the bad
    // byte length itself is rejected with INVALID_ARG.
    let pcm = std::env::temp_dir().join(format!("ws-cli-bad-{}.pcm", std::process::id()));
    std::fs::write(&pcm, b"abc").unwrap(); // 3 bytes: not whole f32s
    let o = whisper(&[
        "transcribe",
        "--model",
        &std::env::var("WS_MODEL").unwrap_or_else(|_| "definitely-missing.bin".into()),
        "--pcm",
        pcm.to_str().unwrap(),
    ]);
    assert!(o.stdout.is_empty());
    if std::env::var("WS_MODEL").is_ok() {
        assert_eq!(o.status.code(), Some(whisper::ERR_INVALID_ARG));
        assert!(stderr(&o).contains("32-bit float"), "{}", stderr(&o));
    } else {
        assert_eq!(o.status.code(), Some(whisper::ERR_NOT_FOUND));
    }
    let _ = std::fs::remove_file(&pcm);
}

#[test]
fn failed_runs_never_print_a_transcript() {
    for args in [
        vec!["transcribe", "--model", "x.bin", "--wav", "y.wav"],
        vec![
            "transcribe",
            "--model",
            "x.bin",
            "--wav",
            "y.wav",
            "--beam-size",
            "7",
        ],
        vec!["not-a-command"],
    ] {
        let o = whisper(&args);
        assert!(!o.status.success());
        assert!(o.stdout.is_empty(), "stdout must stay empty for {args:?}");
        assert!(
            !stderr(&o).trim().is_empty(),
            "stderr must explain {args:?}"
        );
        let code = o.status.code().unwrap_or(0);
        assert!(
            (1..=6).contains(&code),
            "exit code {code} outside the documented 0-6 range"
        );
    }
}
