use std::process::{Command, Output};

fn whisper(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_whisper"))
        .args(args)
        .output()
        .expect("launch CLI")
}

#[test]
fn help_and_version_do_not_need_the_model() {
    let help = whisper(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("transcribe --model"));
    assert!(help.stderr.is_empty());
    let version = whisper(&["--version"]);
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8_lossy(&version.stdout).trim(),
        concat!("whisper ", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn invalid_input_keeps_stdout_empty() {
    let missing = whisper(&["transcribe", "--model", "--wav", "sample.wav"]);
    assert_eq!(missing.status.code(), Some(whisper::ERR_INVALID_ARG));
    assert!(missing.stdout.is_empty());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("--model requires a value"));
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
