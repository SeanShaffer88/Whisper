//! Resampler measurements — quality, timing, and memory of the shipped
//! windowed-sinc resampler against the linear baseline on known
//! signals (44.1/48 kHz → 16 kHz down, 8 kHz → 16 kHz up, plus an
//! above-Nyquist tone that must be filtered, not aliased), and — when
//! WS_SAMPLE points at fixed speech — the same comparison on real
//! audio.
//!
//! Run with output:
//!   cargo test --test resample_bench -- --nocapture
//!
//! The assertions encode the quality bar the shipped resampler must
//! meet; the printed table is the evidence referenced in ROADMAP.md.

use std::time::Instant;

use whisper::audio::{read_wav_file, resample, resample_linear, resample_sinc};

/// Magnitude of a single frequency via Goertzel (consistent scaling
/// cancels in every ratio we take).
fn goertzel_mag(x: &[f32], freq: f64, fs: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * freq / fs;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &v in x {
        let s0 = v as f64 + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
    power.sqrt() * 2.0 / x.len() as f64
}

fn tone(fs: u32, secs: f64, freq: f64, amp: f64) -> Vec<f32> {
    let n = (fs as f64 * secs) as usize;
    (0..n)
        .map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / fs as f64).sin()) as f32)
        .collect()
}

/// SNR of `out` against the analytic tone sampled at the output grid
/// (both resamplers are zero-delay, so no alignment search is needed).
/// Edge samples are skipped: every resampler has boundary transients.
fn snr_vs_analytic(out: &[f32], freq: f64, fs_out: f64, amp: f64) -> f64 {
    let skip = 256;
    if out.len() <= 2 * skip {
        return f64::NEG_INFINITY;
    }
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (i, &v) in out.iter().enumerate().skip(skip).take(out.len() - 2 * skip) {
        let r = amp * (2.0 * std::f64::consts::PI * freq * i as f64 / fs_out).sin();
        sig += r * r;
        let d = v as f64 - r;
        err += d * d;
    }
    if err <= 0.0 {
        return f64::INFINITY;
    }
    10.0 * (sig / err).log10()
}

struct Case {
    from: u32,
    freq: f64,
    kind: &'static str,
}

const CASES: &[Case] = &[
    Case {
        from: 44_100,
        freq: 1_000.0,
        kind: "passband",
    },
    Case {
        from: 44_100,
        freq: 4_000.0,
        kind: "passband",
    },
    Case {
        from: 44_100,
        freq: 10_500.0,
        kind: "alias",
    }, // > 8 kHz → must be filtered
    Case {
        from: 48_000,
        freq: 1_000.0,
        kind: "passband",
    },
    Case {
        from: 48_000,
        freq: 4_000.0,
        kind: "passband",
    },
    Case {
        from: 48_000,
        freq: 12_000.0,
        kind: "alias",
    },
    Case {
        from: 8_000,
        freq: 1_000.0,
        kind: "passband-up",
    },
    Case {
        from: 8_000,
        freq: 3_500.0,
        kind: "passband-up",
    },
];

#[test]
fn resampler_quality_and_timing_vs_linear_baseline() {
    const TO: u32 = 16_000;
    let amp = 0.5;
    println!();
    println!(
        "{:<28} {:>10} {:>10} {:>12} {:>12} {:>12} {:>12}",
        "case",
        "in rate",
        "freq Hz",
        "sinc SNR dB",
        "linear SNR dB",
        "sinc alias dBc",
        "linear alias dBc"
    );
    let mut worst_passband_sinc = f64::INFINITY;
    let mut worst_alias_sinc = f64::NEG_INFINITY;
    for c in CASES {
        let input = tone(c.from, 5.0, c.freq, amp);
        let out_sinc = resample_sinc(&input, c.from, TO);
        let out_linear = resample_linear(&input, c.from, TO);
        let (s_sinc, s_lin) = if c.kind == "alias" {
            // Above the output Nyquist: the "quality" number is how
            // much energy survives at the alias frequency.
            let alias = (c.freq - TO as f64).abs();
            // For upsampling there is no alias case in this table.
            let a_sinc = goertzel_mag(&out_sinc, alias, TO as f64);
            let a_lin = goertzel_mag(&out_linear, alias, TO as f64);
            let to_db = |m: f64| 20.0 * (m / amp).max(1e-12).log10();
            (to_db(a_sinc), to_db(a_lin))
        } else {
            (
                snr_vs_analytic(&out_sinc, c.freq, TO as f64, amp),
                snr_vs_analytic(&out_linear, c.freq, TO as f64, amp),
            )
        };
        println!(
            "{:<28} {:>10} {:>10} {:>12.1} {:>12.1} {:>12} {:>12}",
            format!("{}->{} {}Hz", c.from, TO, c.freq as i64),
            c.from,
            c.freq as i64,
            s_sinc,
            s_lin,
            if c.kind == "alias" {
                format!("{s_sinc:.1}")
            } else {
                "-".into()
            },
            if c.kind == "alias" {
                format!("{s_lin:.1}")
            } else {
                "-".into()
            },
        );
        if c.kind.starts_with("passband") {
            worst_passband_sinc = worst_passband_sinc.min(s_sinc);
        } else {
            worst_alias_sinc = worst_alias_sinc.max(s_sinc);
        }
    }

    // Shipped-path quality bar.
    assert!(
        worst_passband_sinc >= 35.0,
        "sinc passband SNR dropped to {worst_passband_sinc:.1} dB (need >= 35)"
    );
    assert!(
        worst_alias_sinc <= -40.0,
        "sinc alias rejection only {worst_alias_sinc:.1} dBc (need <= -40)"
    );

    // Timing on 10 s of audio, both directions, both resamplers.
    println!();
    println!(
        "{:<24} {:>14} {:>14} {:>14} {:>14}",
        "timing (10 s audio)", "sinc ms", "linear ms", "sinc out KB", "linear out KB"
    );
    for from in [44_100u32, 48_000, 8_000, 16_000] {
        let input = tone(from, 10.0, 440.0, 0.5);
        let runs = 3;
        let t = Instant::now();
        let mut n = 0;
        for _ in 0..runs {
            n = resample_sinc(&input, from, TO).len();
        }
        let sinc_ms = t.elapsed().as_secs_f64() * 1000.0 / runs as f64;
        let t = Instant::now();
        let mut m = 0;
        for _ in 0..runs {
            m = resample_linear(&input, from, TO).len();
        }
        let lin_ms = t.elapsed().as_secs_f64() * 1000.0 / runs as f64;
        println!(
            "{:<24} {:>14.2} {:>14.2} {:>14.1} {:>14.1}",
            format!("{from} -> {TO}"),
            sinc_ms,
            lin_ms,
            n as f64 * 4.0 / 1024.0,
            m as f64 * 4.0 / 1024.0
        );
    }
    // sinc carries a per-call phase table (513 phases x taps x 8 B);
    // report it so the memory claim is measured, not hand-waved.
    let half = (16.0f64 / (16_000.0f64 / 44_100.0f64).min(1.0)).ceil() as usize;
    let taps = 2 * half + 1;
    let table_kb = (256 + 1) * taps * 8 / 1024;
    println!(
        "\nsinc phase table (worst case here, 44.1->16): {} phases x {} taps x 8 B = {} KB",
        256 + 1,
        taps,
        table_kb
    );
    // The shipped dispatcher is exactly the measured sinc path.
    let probe = tone(44_100, 0.05, 440.0, 0.5);
    assert_eq!(
        resample(&probe, 44_100, TO),
        resample_sinc(&probe, 44_100, TO)
    );
}

/// Fixed-speech comparison (needs WS_SAMPLE; runs in the engine CI
/// job where the vendor tree is fetched). Prints linear vs sinc
/// round-trip error on the JFK clip resampled to 44.1/48 kHz and back.
#[test]
fn fixed_speech_roundtrip_measurement() {
    let Ok(sample) = std::env::var("WS_SAMPLE") else {
        eprintln!("WS_SAMPLE not set — skipping fixed-speech measurement");
        return;
    };
    let wav = read_wav_file(&sample).expect("read WS_SAMPLE");
    assert_eq!(wav.sample_rate, 16_000, "fixture should be 16 kHz");
    println!();
    println!(
        "{:<26} {:>16} {:>16} {:>16}",
        "speech detour", "sinc RMS err", "linear RMS err", "sinc/linear ms"
    );
    for mid in [44_100u32, 48_000, 8_000] {
        // Up to the intermediate rate with each resampler, then back.
        let t = Instant::now();
        let up_sinc = resample_sinc(&wav.samples, 16_000, mid);
        let down_sinc = resample_sinc(&up_sinc, mid, 16_000);
        let sinc_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let up_lin = resample_linear(&wav.samples, 16_000, mid);
        let down_lin = resample_linear(&up_lin, mid, 16_000);
        let lin_ms = t.elapsed().as_secs_f64() * 1000.0;
        let rms = |a: &[f32], b: &[f32]| -> f64 {
            let n = a.len().min(b.len());
            let skip = 128;
            let mut e = 0.0f64;
            let mut c = 0usize;
            for i in skip..n.saturating_sub(skip) {
                let d = a[i] as f64 - b[i] as f64;
                e += d * d;
                c += 1;
            }
            (e / c.max(1) as f64).sqrt()
        };
        let e_sinc = rms(&wav.samples, &down_sinc);
        let e_lin = rms(&wav.samples, &down_lin);
        println!(
            "{:<26} {:>16.5} {:>16.5} {:>8.1}/{:.1}",
            format!("16k -> {mid} -> 16k"),
            e_sinc,
            e_lin,
            sinc_ms,
            lin_ms
        );
        assert!(
            e_sinc < 0.15,
            "sinc round-trip error {e_sinc:.4} too high at {mid}"
        );
        assert!((down_sinc.len() as i64 - wav.samples.len() as i64).abs() <= 1);
        assert!((down_lin.len() as i64 - wav.samples.len() as i64).abs() <= 1);
    }
}
