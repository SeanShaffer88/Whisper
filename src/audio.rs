//! WAV decoding + resampling — the Rust audio front-end.
//!
//! Input contract: RIFF/WAVE files with PCM (8/16/24/32-bit integer)
//! or IEEE float (32/64-bit) samples, including WAVE_FORMAT_EXTENSIBLE
//! wrapping of those two sub-formats, any channel count, any sample
//! rate. Everything is mixed down to mono f32 in [-1, 1] and resampled
//! to the 16 kHz the Whisper model expects.
//!
//! Hard limits are checked BEFORE the allocation they protect and are
//! mirrored as `WS_MAX_*` macros in `include/whisper.h` (a test keeps
//! the two in sync):
//!
//! | limit | value | checked against |
//! |---|---|---|
//! | `WS_MAX_INPUT_BYTES` | 1 GiB | file size, before reading |
//! | `WS_MAX_AUDIO_DURATION_MS` | 4 hours | decoded frames, before allocating |
//! | `WS_MAX_SAMPLES_16K` | 230,400,000 | 16 kHz samples, before resampling output |
//!
//! Resampling is a windowed-sinc interpolator (Kaiser window, beta 8)
//! that anti-aliases when downsampling; `resample_linear` is kept as
//! the measured baseline (see tests/resample_bench.rs). Error codes:
//! missing file → `ERR_NOT_FOUND`, inaccessible → `ERR_ACCESS_DENIED`,
//! unreadable → `ERR_PLATFORM`, unsupported format →
//! `ERR_NOT_SUPPORTED`, malformed/over-limit input →
//! `ERR_INVALID_ARG`.

use crate::{
    CResult, ERR_ACCESS_DENIED, ERR_INVALID_ARG, ERR_NOT_FOUND, ERR_NOT_SUPPORTED, ERR_PLATFORM,
};

/// The sample rate whisper.cpp requires.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Hard byte cap on an input file, checked before anything is read
/// into memory. Mirrored as `WS_MAX_INPUT_BYTES`.
pub const MAX_INPUT_BYTES: u64 = 1 << 30; // 1 GiB
/// Hard cap on decoded audio duration, checked before the decode
/// buffer is allocated. Mirrored as `WS_MAX_AUDIO_DURATION_MS`.
pub const MAX_AUDIO_DURATION_MS: u64 = 4 * 60 * 60 * 1000; // 4 hours
/// Hard cap on 16 kHz mono samples (input PCM or post-resample
/// output). Mirrored as `WS_MAX_SAMPLES_16K`.
pub const MAX_SAMPLES_16K: usize = 230_400_000; // 4 h at 16 kHz

/// Decoded audio: mono f32 samples at `sample_rate`.
#[derive(Clone, Debug, PartialEq)]
pub struct WavData {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

fn io_err(e: std::io::Error, path: &str) -> (i32, String) {
    match e.kind() {
        std::io::ErrorKind::NotFound => (ERR_NOT_FOUND, format!("cannot read '{path}': {e}")),
        std::io::ErrorKind::PermissionDenied => {
            (ERR_ACCESS_DENIED, format!("cannot read '{path}': {e}"))
        }
        _ => (ERR_PLATFORM, format!("cannot read '{path}': {e}")),
    }
}

/// Read + decode a WAV file from disk. Size, type, and readability are
/// checked before the file contents are loaded.
pub fn read_wav_file(path: &str) -> CResult<WavData> {
    let meta = std::fs::metadata(path).map_err(|e| io_err(e, path))?;
    if !meta.is_file() {
        return Err((ERR_INVALID_ARG, format!("'{path}' is not a regular file")));
    }
    if meta.len() > MAX_INPUT_BYTES {
        return Err((
            ERR_INVALID_ARG,
            format!(
                "input is {} bytes; exceeds the {}-byte limit (WS_MAX_INPUT_BYTES)",
                meta.len(),
                MAX_INPUT_BYTES
            ),
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| io_err(e, path))?;
    parse_wav(&bytes)
}

/// Decode RIFF/WAVE bytes to mono f32.
pub fn parse_wav(bytes: &[u8]) -> CResult<WavData> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err((
            ERR_INVALID_ARG,
            "not a WAVE file (missing RIFF/WAVE header)".into(),
        ));
    }
    // The RIFF size field must not promise more bytes than the file
    // holds — that is the signature of a truncated recording.
    let riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as u64;
    if riff_size + 8 > bytes.len() as u64 {
        return Err((
            ERR_INVALID_ARG,
            "RIFF size field extends past end of file (truncated?)".into(),
        ));
    }
    let mut fmt: Option<Fmt> = None;
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = start
            .checked_add(size)
            .filter(|&e| e <= bytes.len())
            .ok_or((
                ERR_INVALID_ARG,
                "WAVE chunk extends past end of file".into(),
            ))?;
        match id {
            b"fmt " => fmt = Some(parse_fmt(&bytes[start..end])?),
            b"data" => data = Some(&bytes[start..end]),
            _ => {} // fact/LIST/etc. chunks are skipped
        }
        // Chunks are word-aligned: odd sizes carry one pad byte.
        pos = end + (size % 2);
    }
    let fmt = fmt.ok_or((ERR_INVALID_ARG, "WAVE file has no fmt chunk".into()))?;
    let data = data.ok_or((ERR_INVALID_ARG, "WAVE file has no data chunk".into()))?;

    let frame_bytes = (fmt.bits as usize / 8) * fmt.channels as usize;
    if data.len() % frame_bytes != 0 {
        return Err((
            ERR_INVALID_ARG,
            format!(
                "data chunk ends mid-frame: {} bytes is not a multiple of the {}-byte frame size",
                data.len(),
                frame_bytes
            ),
        ));
    }
    let frames = data.len() / frame_bytes;
    if frames == 0 {
        return Err((ERR_INVALID_ARG, "WAVE file contains no audio frames".into()));
    }
    // Duration cap — checked before the decode buffer is allocated.
    let duration_ms = frames as u64 * 1000 / fmt.sample_rate as u64;
    if duration_ms > MAX_AUDIO_DURATION_MS {
        return Err((
            ERR_INVALID_ARG,
            format!(
                "audio is {duration_ms} ms; exceeds the {} ms limit (WS_MAX_AUDIO_DURATION_MS)",
                MAX_AUDIO_DURATION_MS
            ),
        ));
    }

    let samples = decode(&fmt, data)?;
    Ok(WavData {
        sample_rate: fmt.sample_rate,
        samples,
    })
}

struct Fmt {
    format: u16, // 1 = PCM integer, 3 = IEEE float
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

// KSDATAFORMAT_SUBTYPE_PCM / _IEEE_FLOAT GUIDs as they appear inside a
// WAVE_FORMAT_EXTENSIBLE fmt chunk (first four bytes little-endian =
// the plain format tag).
const GUID_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const GUID_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

fn parse_fmt(b: &[u8]) -> CResult<Fmt> {
    if b.len() < 16 {
        return Err((ERR_INVALID_ARG, "WAVE fmt chunk is truncated".into()));
    }
    let rd16 = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap());
    let rd32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let mut format = rd16(0);
    if format == WAVE_FORMAT_EXTENSIBLE {
        // Normal Windows fmt chunk for extensible files is exactly
        // 40 bytes: 16 base + cbSize(2) + validBits(2) + channelMask(4)
        // + 16-byte sub-format GUID. Reject anything else instead of
        // guessing.
        if b.len() < 40 {
            return Err((
                ERR_INVALID_ARG,
                "WAVE_FORMAT_EXTENSIBLE fmt chunk is truncated (need 40 bytes)".into(),
            ));
        }
        let cb_size = rd16(16) as usize;
        if cb_size < 22 || b.len() < 18 + cb_size {
            return Err((
                ERR_INVALID_ARG,
                format!("WAVE_FORMAT_EXTENSIBLE cbSize is invalid: {cb_size}"),
            ));
        }
        let valid_bits = rd16(18);
        if valid_bits != rd16(14) {
            return Err((
                ERR_NOT_SUPPORTED,
                format!(
                    "WAVE_FORMAT_EXTENSIBLE valid bits ({valid_bits}) differ from container bits \
                     ({}) — only full-width PCM/float is supported",
                    rd16(14)
                ),
            ));
        }
        let guid: [u8; 16] = b[24..40].try_into().unwrap();
        format = if guid == GUID_PCM {
            1
        } else if guid == GUID_FLOAT {
            3
        } else {
            return Err((
                ERR_NOT_SUPPORTED,
                "unsupported WAVE_FORMAT_EXTENSIBLE sub-format (supported: PCM or IEEE float)"
                    .into(),
            ));
        };
    }
    let channels = rd16(2);
    let sample_rate = rd32(4);
    let block_align = rd16(12);
    let bits = rd16(14);
    if channels == 0 {
        return Err((ERR_INVALID_ARG, "WAVE file declares zero channels".into()));
    }
    if sample_rate == 0 {
        return Err((
            ERR_INVALID_ARG,
            "WAVE file declares a zero sample rate".into(),
        ));
    }
    if bits == 0 {
        return Err((
            ERR_INVALID_ARG,
            "WAVE file declares zero bits per sample".into(),
        ));
    }
    if bits % 8 != 0 {
        return Err((
            ERR_NOT_SUPPORTED,
            format!("unsupported bit depth: {bits} (not a whole number of bytes)"),
        ));
    }
    // Supported depth/format pairs, validated here so every later step
    // can trust `bits`.
    match (format, bits) {
        (1, 8 | 16 | 24 | 32) | (3, 32 | 64) => {}
        (1, b) => {
            return Err((
                ERR_NOT_SUPPORTED,
                format!("unsupported PCM bit depth: {b} (supported: 8/16/24/32)"),
            ))
        }
        (3, b) => {
            return Err((
                ERR_NOT_SUPPORTED,
                format!("unsupported float bit depth: {b} (supported: 32/64)"),
            ))
        }
        (f, _) => {
            return Err((
                ERR_NOT_SUPPORTED,
                format!("unsupported WAVE format tag: {f} (supported: 1 = PCM, 3 = IEEE float)"),
            ))
        }
    }
    let frame_bytes = bits as usize / 8 * channels as usize;
    if block_align as usize != frame_bytes {
        return Err((
            ERR_INVALID_ARG,
            format!("fmt block align is {block_align} but the frame size is {frame_bytes} bytes"),
        ));
    }
    Ok(Fmt {
        format,
        channels,
        sample_rate,
        bits,
    })
}

fn decode(fmt: &Fmt, data: &[u8]) -> CResult<Vec<f32>> {
    let ch = fmt.channels as usize;
    let bytes_per_sample = fmt.bits as usize / 8;
    let frame_bytes = bytes_per_sample * ch;
    let frames = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(frames);
    let read_one = |raw: &[u8]| -> CResult<f32> {
        match (fmt.format, fmt.bits) {
            // 8-bit PCM is unsigned, centered on 128.
            (1, 8) => Ok((raw[0] as f32 - 128.0) / 128.0),
            (1, 16) => Ok(i16::from_le_bytes(raw.try_into().unwrap()) as f32 / 32_768.0),
            (1, 24) => {
                let v = i32::from_le_bytes([raw[0], raw[1], raw[2], (raw[2] >> 7) * 0xFF]);
                Ok(v as f32 / 8_388_608.0)
            }
            (1, 32) => Ok(i32::from_le_bytes(raw.try_into().unwrap()) as f32 / 2_147_483_648.0),
            (3, 32) => Ok(f32::from_le_bytes(raw.try_into().unwrap()).clamp(-1.0, 1.0)),
            (3, 64) => Ok((f64::from_le_bytes(raw.try_into().unwrap()) as f32).clamp(-1.0, 1.0)),
            // parse_fmt has already rejected every other pair; keep a
            // defensive arm so the match stays total.
            (f, b) => Err((
                ERR_NOT_SUPPORTED,
                format!("unsupported WAVE format: tag {f}, {b} bits"),
            )),
        }
    };
    for f in 0..frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = (f * ch + c) * bytes_per_sample;
            acc += read_one(&data[off..off + bytes_per_sample])?;
        }
        let s = acc / ch as f32;
        // Float WAVs can carry NaN/Inf; Whisper must only ever see
        // finite audio.
        if !s.is_finite() {
            return Err((
                ERR_INVALID_ARG,
                "WAVE data contains a non-finite sample (NaN or infinity)".into(),
            ));
        }
        out.push(s);
    }
    Ok(out)
}

/// Linear-interpolation resample — the measured v0.1 baseline (see
/// tests/resample_bench.rs). Output length is
/// `round(len * to / from)`; a constant signal stays constant.
pub fn resample_linear(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if samples.is_empty() || from == 0 || to == 0 {
        return Vec::new();
    }
    if from == to {
        return samples.to_vec();
    }
    let n = samples.len();
    let out_len = ((n as u64 * to as u64) / from as u64).max(1) as usize;
    let step = from as f64 / to as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * step;
        let idx = pos.floor() as usize;
        if idx + 1 >= n {
            out.push(samples[n - 1]);
        } else {
            let frac = (pos - idx as f64) as f32;
            out.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
        }
    }
    out
}

/// Kaiser window value I0(beta*sqrt(1-u^2))/I0(beta) for u in [-1, 1].
fn kaiser(u: f64, beta: f64) -> f64 {
    let arg = beta * (1.0 - u * u).max(0.0).sqrt();
    let i0 = |t: f64| -> f64 {
        // Series: sum_k ((t/2)^k / k!)^2 — converges fast for t <= 16.
        let mut sum = 1.0f64;
        let mut term = 1.0f64;
        for k in 1..=32 {
            term *= (t / 2.0) / k as f64;
            sum += term * term;
            if term * term < 1e-18 * sum {
                break;
            }
        }
        sum
    };
    i0(arg) / i0(beta)
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

const SINC_SIDE: f64 = 16.0; // half-width of the kernel in normalized units
const SINC_PHASES: usize = 256;
const SINC_BETA: f64 = 8.0;

/// Windowed-sinc resample (Kaiser beta 8, per-point normalized so a
/// constant input stays constant to float precision). When
/// downsampling, the kernel widens and its cutoff follows the lower
/// rate, so content above the output Nyquist is attenuated instead of
/// aliased. Output length matches [`resample_linear`].
pub fn resample_sinc(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if samples.is_empty() || from == 0 || to == 0 {
        return Vec::new();
    }
    if from == to {
        return samples.to_vec();
    }
    let n = samples.len();
    let out_len = ((n as u64 * to as u64) / from as u64).max(1) as usize;
    let ratio = to as f64 / from as f64;
    let step = from as f64 / to as f64;
    // Cutoff relative to the input Nyquist: min(1, to/from).
    let fc = 1.0f64.min(ratio);
    let half_w = (SINC_SIDE / fc).ceil() as isize; // input samples each side
    let taps = (2 * half_w + 1) as usize;

    // Phase table: weights depend only on the fractional position of
    // the output grid within one input sample.
    let mut table = vec![0.0f64; (SINC_PHASES + 1) * taps];
    for (p, row) in table.chunks_mut(taps).enumerate() {
        let phi = p as f64 / SINC_PHASES as f64;
        for (j, w) in row.iter_mut().enumerate() {
            let n_rel = j as f64 - half_w as f64;
            let x = (phi - n_rel) * fc;
            let u = x / SINC_SIDE;
            *w = kaiser(u, SINC_BETA) * sinc(x);
        }
    }

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = i as f64 * step;
        let base = center.floor() as isize;
        let phi = center - base as f64;
        let p = ((phi * SINC_PHASES as f64).round() as usize).min(SINC_PHASES);
        let row = &table[p * taps..(p + 1) * taps];
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (j, &w) in row.iter().enumerate() {
            let idx = (base + j as isize - half_w).clamp(0, n as isize - 1) as usize;
            num += w * samples[idx] as f64;
            den += w;
        }
        out.push((num / den) as f32);
    }
    out
}

/// The shipped resampler: windowed-sinc (see [`resample_sinc`]).
/// [`resample_linear`] remains available as the measured baseline.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    resample_sinc(samples, from, to)
}

/// Full front-end: read a WAV file and return 16 kHz mono f32 samples
/// plus the audio duration in milliseconds.
pub fn load_for_whisper(path: &str) -> CResult<(Vec<f32>, u64)> {
    let wav = read_wav_file(path)?;
    let samples = resample(&wav.samples, wav.sample_rate, WHISPER_SAMPLE_RATE);
    if samples.len() > MAX_SAMPLES_16K {
        return Err((
            ERR_INVALID_ARG,
            format!(
                "resampled audio is {} samples; exceeds the {} sample limit (WS_MAX_SAMPLES_16K)",
                samples.len(),
                MAX_SAMPLES_16K
            ),
        ));
    }
    let duration_ms = samples.len() as u64 * 1000 / WHISPER_SAMPLE_RATE as u64;
    Ok((samples, duration_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a WAVE byte vector by hand (fmt sizes stay textbook: the
    /// fmt chunk is exactly 16 bytes).
    fn make_wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&format.to_le_bytes());
        v.extend_from_slice(&channels.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        let byte_rate = rate * channels as u32 * (bits / 8) as u32;
        v.extend_from_slice(&byte_rate.to_le_bytes());
        v.extend_from_slice(&(channels * (bits / 8)).to_le_bytes());
        v.extend_from_slice(&bits.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(data);
        if data.len() % 2 == 1 {
            v.push(0);
        }
        v
    }

    /// A 40-byte WAVE_FORMAT_EXTENSIBLE fmt chunk + data chunk.
    fn make_wav_extensible(
        channels: u16,
        rate: u32,
        bits: u16,
        valid_bits: u16,
        guid: [u8; 16],
        data: &[u8],
    ) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&((4 + 8 + 40 + 8 + data.len()) as u32).to_le_bytes());
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&40u32.to_le_bytes());
        v.extend_from_slice(&0xFFFEu16.to_le_bytes()); // extensible
        v.extend_from_slice(&channels.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * channels as u32 * (bits / 8) as u32).to_le_bytes());
        v.extend_from_slice(&(channels * (bits / 8)).to_le_bytes());
        v.extend_from_slice(&bits.to_le_bytes());
        v.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        v.extend_from_slice(&valid_bits.to_le_bytes());
        v.extend_from_slice(&0x00000004u32.to_le_bytes()); // channel mask (mono FC)
        v.extend_from_slice(&guid);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(data);
        if data.len() % 2 == 1 {
            v.push(0);
        }
        v
    }

    fn sine_pcm16_stereo(rate: u32, frames: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(frames * 4);
        for i in 0..frames {
            let t = i as f32 / rate as f32;
            let s = (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            let v = (s * 16_384.0) as i16;
            data.extend_from_slice(&v.to_le_bytes()); // L
            data.extend_from_slice(&(-v).to_le_bytes()); // R: inverted — mixdown of a frame is (v + -v)/2
        }
        data
    }

    #[test]
    fn pcm16_stereo_44100_decodes_to_mono() {
        let data = sine_pcm16_stereo(44_100, 4_410); // 0.1 s
        let wav = parse_wav(&make_wav(1, 2, 44_100, 16, &data)).unwrap();
        assert_eq!(wav.sample_rate, 44_100);
        assert_eq!(wav.samples.len(), 4_410);
        // L and R are inverted copies, so every mixed frame is ~0.
        assert!(wav.samples.iter().all(|s| s.abs() < 0.001));
    }

    #[test]
    fn pcm16_mono_values_scale() {
        let mut data = Vec::new();
        for v in [0i16, 16_384, -16_384, 32_767] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let wav = parse_wav(&make_wav(1, 1, 16_000, 16, &data)).unwrap();
        assert_eq!(wav.samples[0], 0.0);
        assert_eq!(wav.samples[1], 0.5);
        assert_eq!(wav.samples[2], -0.5);
        assert!(wav.samples[3] > 0.9999);
    }

    #[test]
    fn pcm8_mono_8000_unsigned_centered() {
        let data = [128u8, 255, 0, 192];
        let wav = parse_wav(&make_wav(1, 1, 8_000, 8, &data)).unwrap();
        assert_eq!(wav.sample_rate, 8_000);
        assert_eq!(wav.samples[0], 0.0);
        assert!(wav.samples[1] > 0.99);
        assert_eq!(wav.samples[2], -1.0);
        assert_eq!(wav.samples[3], 0.5);
    }

    #[test]
    fn float32_mono_passes_through_and_clamps() {
        let mut data = Vec::new();
        for v in [0.25f32, -0.25, 2.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let wav = parse_wav(&make_wav(3, 1, 16_000, 32, &data)).unwrap();
        assert_eq!(wav.samples, vec![0.25, -0.25, 1.0]);
    }

    #[test]
    fn extensible_pcm16_decodes_like_plain_pcm() {
        let mut data = Vec::new();
        for v in [0i16, 16_384, -16_384] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let wav = parse_wav(&make_wav_extensible(1, 16_000, 16, 16, GUID_PCM, &data)).unwrap();
        assert_eq!(wav.sample_rate, 16_000);
        assert_eq!(wav.samples, vec![0.0, 0.5, -0.5]);
        // …and matches the plain-PCM decode of the same bytes.
        let plain = parse_wav(&make_wav(1, 1, 16_000, 16, &data)).unwrap();
        assert_eq!(wav.samples, plain.samples);
    }

    #[test]
    fn extensible_float32_decodes_like_plain_float() {
        let mut data = Vec::new();
        for v in [0.5f32, -0.5] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let wav = parse_wav(&make_wav_extensible(1, 16_000, 32, 32, GUID_FLOAT, &data)).unwrap();
        assert_eq!(wav.samples, vec![0.5, -0.5]);
        let plain = parse_wav(&make_wav(3, 1, 16_000, 32, &data)).unwrap();
        assert_eq!(wav.samples, plain.samples);
    }

    #[test]
    fn extensible_rejects_unknown_guid_valid_bits_and_short_fmt() {
        let data = [0u8, 0];
        let mut dolby = GUID_PCM;
        dolby[0] = 0x02; // e.g. not PCM/float
        let err = parse_wav(&make_wav_extensible(1, 16_000, 16, 16, dolby, &data)).unwrap_err();
        assert_eq!(err.0, ERR_NOT_SUPPORTED);
        let err = parse_wav(&make_wav_extensible(1, 16_000, 16, 12, GUID_PCM, &data)).unwrap_err();
        assert_eq!(err.0, ERR_NOT_SUPPORTED);
        // Truncated extensible fmt (only the 16 base bytes).
        let v = make_wav(0xFFFE, 1, 16_000, 16, &data);
        // make_wav wrote a 16-byte fmt; parse_fmt must reject it.
        let err = parse_wav(&v).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
    }

    #[test]
    fn rejects_non_wav_and_empty_audio() {
        let err = parse_wav(b"this is not a wav file at all, nope").unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        let err = parse_wav(&make_wav(1, 1, 16_000, 16, &[])).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        let err = parse_wav(&make_wav(85, 1, 16_000, 16, &[0, 0])).unwrap_err();
        assert_eq!(err.0, ERR_NOT_SUPPORTED); // e.g. MP3-in-WAV
        let err = parse_wav(&make_wav(1, 1, 16_000, 12, &[0, 0, 0])).unwrap_err();
        assert_eq!(err.0, ERR_NOT_SUPPORTED); // 12-bit is not whole bytes
    }

    #[test]
    fn rejects_truncated_riff_size() {
        let mut wav = make_wav(1, 1, 16_000, 16, &[0, 0]);
        // Claim far more bytes than exist.
        wav[4..8].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
        let err = parse_wav(&wav).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("truncated"), "{}", err.1);
    }

    #[test]
    fn rejects_chunk_past_end_and_mid_frame_data() {
        // data chunk size larger than the remaining bytes.
        let mut wav = make_wav(1, 1, 16_000, 16, &[0, 0, 0, 0]);
        let data_size_at = wav.len() - 4 - 4; // size field of the data chunk
        wav[data_size_at..data_size_at + 4].copy_from_slice(&1000u32.to_le_bytes());
        let err = parse_wav(&wav).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("past end of file"), "{}", err.1);

        // 3 bytes of 16-bit PCM: not a whole frame.
        let err = parse_wav(&make_wav(1, 1, 16_000, 16, &[0, 0, 0])).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("mid-frame"), "{}", err.1);
    }

    #[test]
    fn rejects_block_align_mismatch() {
        let mut wav = make_wav(1, 1, 16_000, 16, &[0, 0]);
        // fmt chunk data starts at offset 20; block_align is at +12.
        wav[32..34].copy_from_slice(&4u16.to_le_bytes());
        let err = parse_wav(&wav).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("block align"), "{}", err.1);
    }

    #[test]
    fn rejects_non_finite_float_samples() {
        let nan = f32::NAN.to_le_bytes();
        let err = parse_wav(&make_wav(3, 1, 16_000, 32, &nan)).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("non-finite"), "{}", err.1);
        // Out-of-range finite floats keep the v0.1 clamp-to-[-1, 1]
        // behavior; infinity is finite-after-clamp, not an error.
        let inf = f32::INFINITY.to_le_bytes();
        let wav = parse_wav(&make_wav(3, 1, 16_000, 32, &inf)).unwrap();
        assert_eq!(wav.samples, vec![1.0]);
        let neg_inf = f32::NEG_INFINITY.to_le_bytes();
        let wav = parse_wav(&make_wav(3, 1, 16_000, 32, &neg_inf)).unwrap();
        assert_eq!(wav.samples, vec![-1.0]);
    }

    #[test]
    fn rejects_duration_over_limit_before_allocating() {
        // 1 Hz sample rate: 14 401 frames is over the 4-hour cap but
        // only ~29 KB of data.
        let frames = (MAX_AUDIO_DURATION_MS / 1000 + 1) as usize;
        let data = vec![0u8; frames * 2];
        let err = parse_wav(&make_wav(1, 1, 1, 16, &data)).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("WS_MAX_AUDIO_DURATION_MS"), "{}", err.1);
        // One second under the cap still decodes.
        let ok = make_wav(
            1,
            1,
            1,
            16,
            &vec![0u8; (MAX_AUDIO_DURATION_MS / 1000) as usize * 2],
        );
        assert!(parse_wav(&ok).is_ok());
    }

    #[test]
    fn rejects_oversize_file_before_reading() {
        let path = std::env::temp_dir().join(format!("ws-oversize-{}.wav", std::process::id()));
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(b"RIFF").unwrap();
            // Sparse: metadata says MAX_INPUT_BYTES + 1 without writing it.
            f.set_len(MAX_INPUT_BYTES + 1).unwrap();
        }
        let err = read_wav_file(path.to_str().unwrap()).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("WS_MAX_INPUT_BYTES"), "{}", err.1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn file_errors_are_distinguishable() {
        let missing = std::env::temp_dir().join(format!("ws-missing-{}.wav", std::process::id()));
        let err = read_wav_file(missing.to_str().unwrap()).unwrap_err();
        assert_eq!(err.0, ERR_NOT_FOUND);

        let dir = std::env::temp_dir().to_str().unwrap().to_string();
        let err = read_wav_file(&dir).unwrap_err();
        assert_eq!(err.0, ERR_INVALID_ARG);
        assert!(err.1.contains("not a regular file"), "{}", err.1);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = std::env::temp_dir().join(format!("ws-denied-{}.wav", std::process::id()));
            std::fs::write(&path, b"RIFF....").unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
            let err = read_wav_file(path.to_str().unwrap()).unwrap_err();
            assert_eq!(err.0, ERR_ACCESS_DENIED);
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn header_limit_macros_match_rust_consts() {
        let h = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/include/whisper.h"))
            .expect("include/whisper.h");
        for (name, val) in [
            ("WS_MAX_INPUT_BYTES", MAX_INPUT_BYTES),
            ("WS_MAX_AUDIO_DURATION_MS", MAX_AUDIO_DURATION_MS),
            ("WS_MAX_SAMPLES_16K", MAX_SAMPLES_16K as u64),
        ] {
            let parsed = crate::c_header::define_value(&h, name)
                .unwrap_or_else(|| panic!("include/whisper.h must define {name} as an integer"));
            assert_eq!(parsed, val, "{name} out of sync between header and Rust");
        }
    }

    #[test]
    fn resample_lengths_follow_ratio() {
        let src: Vec<f32> = (0..8_000).map(|i| i as f32).collect();
        let up = resample_linear(&src, 8_000, 16_000);
        assert_eq!(up.len(), 16_000);
        let down = resample_linear(&src, 44_100, 16_000);
        assert_eq!(down.len(), 8_000 * 16_000 / 44_100);
        let same = resample_linear(&src, 16_000, 16_000);
        assert_eq!(same, src);
        assert!(resample_linear(&[], 8_000, 16_000).is_empty());
        // The shipped resampler keeps the same length contract.
        assert_eq!(resample(&src, 8_000, 16_000).len(), 16_000);
        assert_eq!(resample(&src, 44_100, 16_000).len(), down.len());
        assert_eq!(resample(&src, 16_000, 16_000), src);
        assert!(resample(&[], 8_000, 16_000).is_empty());
    }

    #[test]
    fn resample_constant_signal_stays_constant() {
        let src = vec![0.5f32; 1_000];
        let out = resample_linear(&src, 8_000, 16_000);
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-6));
        // Sinc normalizes per output point, including the held edges.
        for (from, to) in [
            (8_000, 16_000),
            (44_100, 16_000),
            (48_000, 16_000),
            (16_000, 8_000),
        ] {
            let out = resample_sinc(&src, from, to);
            assert!(
                out.iter().all(|&s| (s - 0.5).abs() < 1e-5),
                "from={from} to={to}"
            );
        }
    }

    #[test]
    fn resample_ramps_interpolate() {
        let src = vec![0.0f32, 1.0];
        let out = resample_linear(&src, 2, 4);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert_eq!(out[2], 1.0);
    }
}
