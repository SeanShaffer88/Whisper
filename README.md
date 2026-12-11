# Whisper

Add offline speech-to-text to a Windows app using a local model.

**On this page:** [Start here](#start-here) · [Guide](#help-and-reference)

## Start here

Download the developer package. It needs a separate Whisper model; this is a library rather than a desktop recorder.

[Downloads](https://github.com/SeanShaffer88/Whisper/releases)

Offline speech-to-text behind one clean C ABI — DLL #5 in the Windows DLL Collection.

Load a ggml Whisper model once, then transcribe WAV files (or raw PCM buffers you already have) with a single call that returns JSON. Everything runs locally against the model file you supply: no network, no accounts, no audio ever leaving the machine.

### C example (error handling and freeing included)

```c
#include <whisper.h>
#include <stdio.h>

int main(void) {
    /* Load a model — 0 means failure; ask why. */
    uint64_t ctx = ws_context_create("ggml-tiny.en.bin");
    if (ctx == 0) {
        fprintf(stderr, "model load failed (%d): %s\n",
                ws_last_error_code(), ws_last_error());
        return 1;
    }

    /* Transcribe: one JSON object, or NULL + error. */
    char *json = ws_transcribe_wav(ctx, "jfk.wav", NULL, 0);
    if (json == NULL) {
        fprintf(stderr, "transcription failed (%d): %s\n",
                ws_last_error_code(), ws_last_error());
        ws_context_free(ctx);
        return 1;
    }
    puts(json);   /* {"text":"...","language":"en","duration_ms":11000,
                    "segments":[{"start_ms":0,"end_ms":11000,"text":"..."}]} */
    ws_free_string(json);   /* every returned char* is freed with this */

    ws_context_free(ctx);   /* WS_OK; freeing again is WS_ERR_NOT_FOUND */
    return 0;
}
```

New in v0.2: word-level timings (`WS_FLAG_WORD_TIMES`), beam search and
the other decoding knobs through the size-tagged `ws_transcribe_options`
(`ws_transcribe_wav_ex`), and `ws_transcribe_pcm` for audio you already
hold in memory. See [the C ABI table](#c-abi-includewhisperh).

## Help and reference

<details>
<summary>Usage and troubleshooting</summary>

## Command line (copy-paste)

The ZIP ships `whisper.exe`. From a build tree it is `target/release/whisper.exe`:

```bat
whisper transcribe --model ggml-tiny.en.bin --wav "my recording.wav"
```

One JSON object goes to **stdout** (nothing else, ever); failures print
`whisper: <reason>` on **stderr** and exit with the library's error code
(`1` bad argument, `2` not supported by this build, `3` file not found,
`4` access denied, `5` platform/model failure, `6` internal). Useful
flags — all validated before the model is touched:

| Flag | Meaning |
|---|---|
| `--language en` | Force a language (`auto`/omitted = detect) |
| `--translate` | Translate to English (multilingual models) |
| `--no-segments` | Only text + language + duration |
| `--word-times` | Add per-segment `words` arrays |
| `--pcm file.pcm` / `--pcm -` | Raw mono 16 kHz little-endian f32 instead of WAV |
| `--beam-size 5` | Beam search (0–64; 0 = greedy) |
| `--temperature 0.7 --temperature-inc 0.2` | Temperature fallback |
| `--no-speech-thold 0.6 --logprob-thold -1.0 --entropy-thold 2.4` | Segment thresholds (no-speech within 0–1) |
| `--dtw` | DTW token timestamps (context-level; pairs with `--word-times`) |

Engine log chatter is **off by default**; set `WHISPER_LOG=1`
(warnings/errors) or `WHISPER_LOG=2` (+info) to see it on stderr — at
most 500 lines per process. Nothing is uploaded.

## Prerequisites

- **Using the ZIP:** a 64-bit Windows machine. Nothing else — no
  runtime, no VC redist beyond what Windows already has, no model.
- **Building from source:** Rust (declared minimum 1.80), CMake, and
  MSVC build tools (VS 2019/2022 with the C++ workload). `fetch.sh` /
  `fetch.ps1` pull the pinned whisper.cpp tree; without it the crate
  still builds and tests as engine-less (entry points report
  `WS_ERR_NOT_SUPPORTED`).

## Models (you supply these)

Bring your own ggml-format Whisper model (`ggml-*.bin`, from the
whisper.cpp project). The model is a runtime input, never bundled,
never downloaded by the library. Rough guide:

| Model | Size | Character |
|---|---|---|
| tiny / tiny.en | ~75 MB | Fastest; rough edges on names and punctuation |
| base / base.en | ~140 MB | Solid default for clear speech |
| small / small.en | ~460 MB | Noticeably better accuracy, still real-time on modest CPUs |
| medium / large | ~1.5–3 GB | Best accuracy; wants a decent CPU (or patience) |

`.en` models are English-only and a bit more accurate on English (forcing
another language on them is an error, not silent English). Multilingual
builds detect the language and support `--translate` / `WS_FLAG_TRANSLATE`.

## Audio input and limits

- **WAV files:** PCM 8/16/24/32-bit or IEEE float 32/64-bit, including
  `WAVE_FORMAT_EXTENSIBLE` PCM/float, any channel count, any sample
  rate. Channels mix to mono; audio resamples to 16 kHz internally
  (windowed-sinc, measured in `tests/resample_bench.rs`).
- **Raw PCM:** `ws_transcribe_pcm` takes mono, 16 kHz, 32-bit float,
  little-endian samples — count in *samples*, not bytes. The buffer is
  only read during the call; you keep ownership.
- **Limits (checked before allocation):** 1 GiB per input file,
  4 hours of audio, 230,400,000 samples per PCM call
  (`WS_MAX_INPUT_BYTES`, `WS_MAX_AUDIO_DURATION_MS`, `WS_MAX_SAMPLES_16K`).
  RIFF structure, format, frame alignment, and finite samples are
  validated with distinct errors — a corrupt file fails cleanly, it
  does not crash or allocate absurdly.

## Not included (stated plainly)

- **No MP3/FLAC/Ogg decoding** — WAV and raw PCM only; convert other
  formats with your own decoder (or decode once and use
  `ws_transcribe_pcm`).
- **No microphone, recorder UI, or streaming/partial results** — the
  library is synchronous: a long file blocks the calling thread.
- **No diarization** — segments carry no speaker labels.
- **CPU inference only** — GPU backends are compiled out (`use_gpu` is
  forced off for determinism).
- **No runtime downloads, accounts, telemetry, MCP, or default data
  collection of any kind.**
- Release binaries are **unsigned** (the package job reports the
  Authenticode status rather than hiding it).

## Threading

Distinct contexts may transcribe in parallel. One context is used by
one thread at a time — concurrent calls on the same handle are
serialized by the library, never corrupting state, and freeing a handle
mid-call on another thread is safe (the context dies when the call
finishes; the handle is invalid immediately).

## How it is built

The Rust crate is zero-dependency. The recognition engine is
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT), treated
the way this collection treats every upstream: **never committed,
always pinned**.

- `pins.txt` records the exact version, URL, and SHA-256 of the
  whisper.cpp source tarball and of the test-fixture models.
- `fetch.sh` / `fetch.ps1` download into `vendor/` (gitignored) and
  refuse to proceed on a hash mismatch (`--source` / `--model` split
  so test jobs need not fetch the engine, and builds need not fetch
  models).
- `build.rs` configures and builds whisper.cpp + ggml as **static
  libraries** with CMake (Release; shared libs, examples, tests, and
  server off; `GGML_NATIVE=OFF` so the DLL runs on machines other than
  the builder; `GGML_OPENMP=OFF` so there is no OpenMP runtime
  dependency) and links them into the DLL.

```sh
./fetch.sh --source   # or .\fetch.ps1 -Source on Windows
cargo build --release
```

Without the fetch step the crate still builds and unit-tests, and the
engine entry points report `WS_ERR_NOT_SUPPORTED` — so linting and
logic tests never need the ~90 MB download. (If you built *before*
fetching and the engine seems missing afterwards, `cargo clean -p
whisper` clears cargo's cached build probe; the fetch scripts stamp
the vendored header to make this a non-issue in the normal flow.)

## C ABI (`include/whisper.h`)

| Function | Purpose |
|---|---|
| `ws_version`, `ws_version_major/minor/patch` | Version ("0.2.0") |
| `ws_context_create(model_path)` | Load a model → context handle, or 0 + `ws_last_error` |
| `ws_context_create_ex(model_path, opts)` | Load with `ws_context_options` (DTW) |
| `ws_context_free(ctx)` | Release a context (`WS_ERR_NOT_FOUND` for a bad handle) |
| `ws_transcribe_wav(ctx, wav_path, lang, flags)` | Transcribe → caller-owned JSON string, or NULL + `ws_last_error` |
| `ws_transcribe_pcm(ctx, samples, n_samples, lang, flags)` | Same, from a mono 16 kHz f32 buffer |
| `ws_transcribe_wav_ex` / `ws_transcribe_pcm_ex` | As above with `ws_transcribe_options` (size/version-tagged) |
| `ws_transcribe_options_init` / `ws_context_options_init` | Fill structs with documented defaults |
| `ws_free_string(s)` | Free a returned string |
| `ws_last_error`, `ws_last_error_code` | Thread-local error detail |

Error codes are the collection's shared 0–6: `WS_OK`,
`WS_ERR_INVALID_ARG`, `WS_ERR_NOT_SUPPORTED`, `WS_ERR_NOT_FOUND`,
`WS_ERR_ACCESS_DENIED`, `WS_ERR_PLATFORM`, `WS_ERR_INTERNAL`. A missing
model file is `NOT_FOUND` on every build; a file that exists but is not
a loadable ggml model is `PLATFORM`; an engine-less build reports
`NOT_SUPPORTED`.

Transcription parameters: `lang` is a code like `"en"` / `"de"`, or
NULL / `"auto"` / `""` to auto-detect — checked for syntax before the
model loads, looked up against whisper's own table when the engine is
present, and never guessed when detection fails. Flags:
`WS_FLAG_TRANSLATE` (decode to English), `WS_FLAG_NO_SEGMENTS` (omit
the `segments` array), `WS_FLAG_WORD_TIMES` (add per-segment `words`:
`{"word","start_ms","end_ms"}` grouped on whitespace, only when
requested, only inside segments). Decoding defaults are greedy with
whisper.cpp's defaults; the `ws_transcribe_options` struct (first8
bytes always read, size/version checked) adds beam size, temperature
+ fallback increment, and the no-speech/logprob/entropy thresholds.

**Threading:** distinct contexts may transcribe in parallel. One
context is used by one thread at a time — concurrent calls on the same
handle are serialized by the library, never corrupting state, and
freeing a handle mid-call on another thread is safe (the context dies
when the call finishes; the handle is invalid immediately).

</details>

<details>
<summary>Versions and roadmap</summary>

## Roadmap

See ROADMAP.md — every candidate ends up shipped-and-verified,
deferred (with its next check), or out of scope.

</details>

<details>
<summary>Build, tests and automation</summary>

## Verification

- Unit tests: WAV decode (PCM16 stereo, PCM8, float, RIFF edge cases),
  limit checks before allocation, resampler math with measured quality
  bars, JSON shape/escaping, FFI lifecycle errors (repeated load/use/free,
  shared handles, free-during-in-flight), options struct versioning,
  header/const sync, the registry contract, CLI validation ordering.
- **End-to-end proof** (`tests/e2e.rs`, env-gated): transcribes the JFK
  sample that ships in the whisper.cpp tree with the pinned
  `ggml-tiny.en` test model and asserts the transcript contains
  "fellow Americans" — plus PCM-vs-WAV parity, word-times grouping,
  beam/temperature/no-speech knobs, DTW, Unicode paths, lifecycle under
  threads, 44.1/48/8 kHz detours, and a quiet-stderr check. Runs in
  the engine CI job, where the MSVC link of whisper.cpp+ggml is proven
  too. A separate **engine-absent** job proves the clean-checkout
  contract with no fetch at all.
- **C caller proof** (`tests/c_smoke.c`, `tests/c_compat_v011.c`):
  compiled against the shipped header + import lib, run against the
  built DLL and again against the **zip-extracted** copy in
  `package.ps1` — including a v0.1.1-style client that only knows the
  old function set.
- **Resampler measurement** (`tests/resample_bench.rs`): Goertzel
  passband/alias ratios, timing table, and the fixed-speech detour
  check; the shipped `resample()` path is asserted to be the measured
  sinc path.
- One engine behavior worth knowing: language auto-detection is
  whisper.cpp's own, and on an English-only (`.en`) model it can
  misfire (the JFK clip auto-detects as `"sq"` with raw whisper.cpp —
  verified with a pure-C call against the pinned build). The DLL
  therefore reports `"en"` for non-multilingual models (via
  `whisper_is_multilingual`) and only surfaces detection for
  multilingual ones.

</details>
