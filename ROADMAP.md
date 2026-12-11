# Whisper Roadmap

Every candidate gets an outcome: **shipped and verified**, **deferred**
(with the reason and the exact next check), or **out of scope**. Nothing
is marked shipped without a test that exercises it.

## Shipped and verified (v0.2.0)

- **In-memory transcription** — `ws_transcribe_pcm` / `_ex` (mono 16 kHz
  f32, sample count, caller keeps ownership; empty/over-limit/non-finite
  rejected before allocation). Verified: engine-present parity test
  (PCM vs WAV byte-for-byte), CLI file + stdin routes, negative byte
  fixtures, C caller proof (`c_smoke --full`).
- **Decoding controls** — size/version-tagged `ws_transcribe_options`
  with beam search, temperature fallback, no-speech/logprob/entropy
  thresholds, opt-in word times (`WS_FLAG_WORD_TIMES`, real token
  grouping, words only inside segments and only when requested), plus
  `ws_context_options` with `WS_CTX_FLAG_DTW` as a separately tested
  context option. Matching CLI flags: `--beam-size --temperature
  --temperature-inc --no-speech-thold --logprob-thold --entropy-thold
  --word-times --dtw`. Verified: option-struct contract tests, CLI
  validation-before-load tests, engine-present e2e (beam/temp/knobs,
  word grouping reconstructs segment text, DTW word times), C smoke.
- **Better resampling** — windowed-sinc resampler shipped as the
  default path. Measured (`tests/resample_bench.rs`, debug build):
  passband SNR 76–140 dB vs 55–224 dB linear; **alias rejection −87 dBc
  (10.5 kHz @ 44.1 k) and −101 dBc (12 kHz @ 48 k) vs −1.7 / 0.0 dBc
  linear** — the deciding column. Timing per 10 s of audio: ~235–240 ms
  (44.1/48 k→16 k) and ~95 ms (8 k→16 k) debug build; linear ~4 ms;
  identity path 0.06 ms. Memory: 182 KB phase table + same output
  buffer as linear. Quality bars asserted in-test: passband ≥ 35 dB,
  alias ≤ −40 dBc. Fixed speech survives 44.1/48/8 kHz detours
  (engine-present e2e).
- **Input validation before allocation** — byte/duration/sample limits
  and RIFF structure/format/frame checks run before any buffer is
  sized; incomplete samples rejected; floats must be finite. Error
  codes 0–6 distinguishable, with tests for the ordering.
- **Language handling** — explicit syntax validation before model
  load; engine-present lookup via `whisper_lang_id`; English-only
  models reject other forced languages; a failed detection never
  reports a guessed language (documented error instead).

## Deferred (with reason and next check)

- **MP3/FLAC/Ogg input** — evaluated: every permissive decoder option
  (minimp3, dr_mp3, dr_flac, stb_vorbis) means vendoring C sources
  with their own build stories, or a Rust crate dependency, which
  breaks the zero-dependency rule this collection keeps. The WAV path
  plus `ws_transcribe_pcm` covers hosts that already decode audio.
  **Next check:** if a concrete host app needs file-based MP3 without
  its own decoder, revisit with that app's constraints (license list,
  build impact) before promising anything.
- **Streaming / partial results** — needs an FFI callback contract
  (threading + lifetime + partial JSON schema) designed and tested
  against a real capture loop first. **Next check:** write the
  contract as a design note with a headless producer test (feeding
  chunks from a file), then implement behind an additive `ws_*_stream`
  API; mark shipped only when that test runs in CI.
- **GPU backends** — would be an opt-in build feature (Vulkan/CUDA)
  without changing the CPU default or the ABI. No GPU hardware in this
  environment to measure or verify on. **Next check:** on a GPU
  machine, build with the feature, run the JFK e2e + resample bench
  equivalents, compare time/memory against the CPU baseline; ship the
  feature only with those numbers recorded here.

## Out of scope (collection-level decisions)

- Diarization (speaker labels) — not planned for this collection.
- Desktop recorder UI — this is a library and a CLI, not an app.
- MCP integration — no verified local need exists; not added.
- Bundled models, runtime downloads, accounts, telemetry, default data
  collection — never; inference is offline against caller-supplied
  ggml models.

## v0.1 (superseded)

Vendored whisper.cpp engine (pinned, hash-verified, statically linked),
ggml model contexts behind u64 handles, WAV→JSON transcription with
segments, greedy decoding, language auto-detect or force, translate
flag, CPU-only. Proven end-to-end locally (JFK sample, tiny.en) and in
Windows CI.
