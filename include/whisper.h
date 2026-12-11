/* Whisper.dll — offline speech-to-text behind one clean C ABI.
 *
 * Load a ggml Whisper model once, transcribe WAV files (or raw PCM
 * buffers) many times:
 *
 *     uint64_t ctx = ws_context_create("ggml-base.en.bin");
 *     char *json = ws_transcribe_wav(ctx, "speech.wav", NULL, 0);
 *     // {"text": "...", "language": "en", "duration_ms": 11000,
 *     //  "segments": [{"start_ms": 0, "end_ms": 11000, "text": "..."}]}
 *     ws_free_string(json);
 *     ws_context_free(ctx);
 *
 * Everything runs locally against the model file you supply; no audio
 * or text ever leaves the machine.
 *
 * Strings are UTF-8. Returned char* are caller-owned: free with
 * ws_free_string(). Errors: thread-local ws_last_error() /
 * ws_last_error_code().
 *
 * Threading: distinct contexts may transcribe in parallel. One context
 * must be used by one thread at a time — concurrent calls on the same
 * handle are serialized by the library, and freeing a handle while a
 * transcription is in flight on another thread is safe (the context
 * dies when the call finishes; the handle is invalid immediately).
 *
 * Input limits (checked before anything is allocated; see README):
 *   WS_MAX_INPUT_BYTES        1 GiB per input file
 *   WS_MAX_AUDIO_DURATION_MS  4 hours of audio
 *   WS_MAX_SAMPLES_16K        230400000 mono 16 kHz samples per call
 *
 * NOTE: this header declares the DLL's own ABI. It is not the
 * whisper.cpp engine header, despite the file name — if you vendor
 * both, include them from different directories. */
#ifndef WHISPER_DLL_H
#define WHISPER_DLL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(WS_BUILD)
#define WS_API __declspec(dllexport)
#elif defined(_WIN32)
#define WS_API __declspec(dllimport)
#else
#define WS_API
#endif

enum {
    WS_OK = 0,
    WS_ERR_INVALID_ARG = 1,
    WS_ERR_NOT_SUPPORTED = 2,
    WS_ERR_NOT_FOUND = 3,
    WS_ERR_ACCESS_DENIED = 4,
    WS_ERR_PLATFORM = 5,
    WS_ERR_INTERNAL = 6
};

/* Hard input limits — kept in sync with src/audio.rs by a test. */
#define WS_MAX_INPUT_BYTES        1073741824ull /* 1 GiB */
#define WS_MAX_AUDIO_DURATION_MS  14400000ull   /* 4 hours */
#define WS_MAX_SAMPLES_16K        230400000ull  /* 4 hours at 16 kHz */

/* ws_transcribe_* flags. Unknown bits are ignored. */
#define WS_FLAG_TRANSLATE    (1u << 0) /* decode to English */
#define WS_FLAG_NO_SEGMENTS  (1u << 1) /* omit the segments array */
#define WS_FLAG_WORD_TIMES   (1u << 2) /* add a per-segment "words" array */

/* ws_context_options flags. Unknown bits are ignored. */
#define WS_CTX_FLAG_DTW      (1u << 0) /* DTW token timestamps (costs
                                        * memory + compute; separate
                                        * from WS_FLAG_WORD_TIMES) */

/* Version tag of ws_transcribe_options / ws_context_options. A struct
 * with any other version is rejected with WS_ERR_INVALID_ARG. */
#define WS_TRANSCRIBE_OPTIONS_VERSION  1u
#define WS_CONTEXT_OPTIONS_VERSION     1u

/* Per-call decoding options for ws_transcribe_*_ex. Zero-initialized
 * or ws_transcribe_options_init()-filled structs are valid; a NULL
 * pointer means "library defaults" (greedy decoding, no word times).
 *
 * struct_size + version are checked first, so the struct can grow:
 * fields beyond struct_size keep their defaults, and a version this
 * build does not know is rejected instead of misread. */
typedef struct ws_transcribe_options {
    uint32_t struct_size;      /* sizeof(ws_transcribe_options) */
    uint32_t version;          /* WS_TRANSCRIBE_OPTIONS_VERSION */
    uint32_t flags;            /* WS_FLAG_* */
    uint32_t beam_size;        /* 0 = greedy (default); 1..64 = beam search */
    float temperature;         /* initial decoding temperature (default 0.0) */
    float temperature_inc;     /* fallback step when confidence is low (default 0.2) */
    float no_speech_thold;     /* no-speech probability threshold, 0..1 (default 0.6) */
    float logprob_thold;       /* average logprob threshold (default -1.0) */
    float entropy_thold;       /* entropy threshold (default 2.4) */
} ws_transcribe_options;

/* Per-context options for ws_context_create_ex. NULL = defaults. */
typedef struct ws_context_options {
    uint32_t struct_size;      /* sizeof(ws_context_options) */
    uint32_t version;          /* WS_CONTEXT_OPTIONS_VERSION */
    uint32_t flags;            /* WS_CTX_FLAG_* */
    uint32_t reserved;         /* must be 0 */
} ws_context_options;

/* Fill an options struct with this build's defaults. */
WS_API void ws_transcribe_options_init(ws_transcribe_options *opts);
WS_API void ws_context_options_init(ws_context_options *opts);

/* "0.2.0" — static string, do not free. */
WS_API const char *ws_version(void);
WS_API uint32_t ws_version_major(void);
WS_API uint32_t ws_version_minor(void);
WS_API uint32_t ws_version_patch(void);

/* Load a ggml-format Whisper model; returns a context handle (never
 * 0), or 0 on failure. NOT_FOUND: the file does not exist.
 * NOT_SUPPORTED: this build has no engine compiled in. PLATFORM: the
 * file exists but is not a loadable ggml Whisper model.
 * ws_context_create_ex additionally accepts ws_context_options (NULL =
 * defaults; see WS_CTX_FLAG_DTW). */
WS_API uint64_t ws_context_create(const char *model_path);
WS_API uint64_t ws_context_create_ex(const char *model_path,
                                     const ws_context_options *opts);

/* Free a context. WS_OK, or WS_ERR_NOT_FOUND for an unknown handle. */
WS_API int ws_context_free(uint64_t ctx);

/* Transcribe a WAV file (PCM 8/16/24/32-bit or IEEE float, WAVE_FORMAT_EXTENSIBLE
 * PCM/float included, any channel count, any sample rate; resampled internally to
 * 16 kHz mono). lang: "en", "de", ... or NULL / "auto" / "" to auto-detect.
 * Returns a caller-owned JSON string, or NULL on failure. */
WS_API char *ws_transcribe_wav(uint64_t ctx, const char *wav_path,
                               const char *lang, uint32_t flags);

/* Transcribe a raw PCM buffer. The samples are mono, 16 kHz, 32-bit
 * float, native little-endian on all supported platforms, with values
 * in [-1, 1]; n_samples is the sample count (not bytes). The buffer is
 * only read during this call — the caller keeps ownership and may
 * reuse or free it as soon as the call returns. NULL samples, 0
 * samples, non-finite samples, or counts above WS_MAX_SAMPLES_16K are
 * rejected with WS_ERR_INVALID_ARG. Same JSON result and flags as
 * ws_transcribe_wav. */
WS_API char *ws_transcribe_pcm(uint64_t ctx, const float *samples,
                               uint64_t n_samples, const char *lang,
                               uint32_t flags);

/* _ex variants: size/version-tagged decoding options; opts may be NULL
 * for library defaults (greedy, no word times). */
WS_API char *ws_transcribe_wav_ex(uint64_t ctx, const char *wav_path,
                                  const char *lang,
                                  const ws_transcribe_options *opts);
WS_API char *ws_transcribe_pcm_ex(uint64_t ctx, const float *samples,
                                  uint64_t n_samples, const char *lang,
                                  const ws_transcribe_options *opts);

WS_API void ws_free_string(char *s);
WS_API const char *ws_last_error(void);
WS_API int ws_last_error_code(void);

#ifdef __cplusplus
}
#endif

#endif /* WHISPER_DLL_H */
