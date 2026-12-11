# Changelog

## 0.2.0

You can now feed audio straight from memory — no temp WAV file — and get
back word-level timings, beam search, and the other decoding knobs the
engine always had but the library never exposed. Files still work exactly
as before; so do every existing flag, error code, and JSON field.

Recording at 44.1 kHz or 48 kHz now transcribes noticeably more
accurately: the internal resampler was measured against the old one
(aliasing down from about 0 dB to below −85 dB) and replaced with a
windowed-sinc one that stays small (about 180 KB of tables) and fast
(a few hundred milliseconds per ten seconds of audio).

A malformed input file is now caught before anything big is allocated,
with a clearer error; a missing, unreadable, unsupported, or corrupt
model file gets its own distinct error code; the command-line tool
validates every flag before it touches a model. The DLL is quiet by
default — engine chatter on stderr is opt-in via `WHISPER_LOG`.

Nothing here downloads anything, and there is still no telemetry,
accounts, or services of any kind.

## 0.1.1

You can now turn a WAV recording into a transcript from the terminal. The
recording stays on your computer, and local assistants can read the result
without scraping a window.
