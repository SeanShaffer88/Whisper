/* C caller proof — compiled against the SHIPPED include/whisper.h and
 * the import library, then run against the built DLL. This is the
 * "a C program can actually drive this library" test:
 *
 *   c_smoke --abi  <path-to-whisper.dll> [expected-version]
 *       Model-free ABI contract: symbols resolve, error codes are the
 *       documented0..6 set, limits/constants match the header, the
 *       options structs init to spec, and validation order holds.
 *
 *   c_smoke --full <path-to-whisper.dll> <model> <wav>
 *       Real transcription: the JFK line, word times, lifecycle.
 *
 * Built by CI (scripts/c-smoke.ps1) and by package.ps1 against the
 * staged header/import lib — never against intermediate build trees.
 * Windows-only: the shipped deliverable is a Windows DLL. */
#include <whisper.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static HMODULE g_dll;
static int load_dll(const char *path)
{
    g_dll = LoadLibraryA(path);
    if (!g_dll) {
        fprintf(stderr, "LoadLibraryA(%s) failed: %lu\n", path, GetLastError());
        return 0;
    }
    return 1;
}
#else
#error "c_smoke targets the shipped Windows DLL"
#endif

static int failures;
#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);       \
            failures++;                                                   \
        }                                                                 \
    } while (0)

static int contains_ci(const char *hay, const char *needle)
{
    /* ASCII lowercase scan — the transcript may vary in casing. */
    size_t n = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < n && p[i]) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
            if (a != b) break;
            i++;
        }
        if (i == n) return 1;
    }
    return 0;
}

static int run_abi(const char *dll, const char *expected_version)
{
    if (!load_dll(dll)) return 1;

    /* Version agreement: runtime string, and optionally the caller's
     * expected version (tag / Cargo version / CLI --version). */
    const char *v = ws_version();
    CHECK(v != NULL && v[0] != '\0', "ws_version() must return a string");
    printf("ws_version() = %s\n", v ? v : "(null)");
    if (expected_version && v) {
        CHECK(strcmp(v, expected_version) == 0, "ws_version() disagrees with expected");
    }

    /* Fresh thread: last error starts at OK. */
    CHECK(ws_last_error_code() == WS_OK, "initial error code must be WS_OK");

    /* Model-file errors: missing file -> NOT_FOUND, bad args -> INVALID. */
    CHECK(ws_context_create("no-such-model.bin") == 0, "missing model must fail");
    CHECK(ws_last_error_code() == WS_ERR_NOT_FOUND, "missing model -> NOT_FOUND (3)");
    CHECK(ws_context_create(NULL) == 0, "NULL model must fail");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "NULL model -> INVALID_ARG (1)");

    /* Options init fills the documented defaults. */
    ws_transcribe_options o;
    memset(&o, 0xAB, sizeof o);
    ws_transcribe_options_init(&o);
    CHECK(o.struct_size == (uint32_t)sizeof(ws_transcribe_options), "struct_size");
    CHECK(o.version == WS_TRANSCRIBE_OPTIONS_VERSION, "version");
    CHECK(o.flags == 0, "default flags");
    CHECK(o.beam_size == 0, "default greedy");
    CHECK(o.temperature == 0.0f, "default temperature");
    CHECK(o.temperature_inc > 0.0f, "default temperature_inc");
    CHECK(o.no_speech_thold > 0.0f && o.no_speech_thold <= 1.0f, "default no-speech");

    ws_context_options co;
    memset(&co, 0xAB, sizeof co);
    ws_context_options_init(&co);
    CHECK(co.struct_size == (uint32_t)sizeof(ws_context_options), "ctx struct_size");
    CHECK(co.flags == 0, "ctx default flags");

    /* Header limits must match what the DLL enforces. */
    CHECK(WS_MAX_INPUT_BYTES == 1073741824ull, "1 GiB input cap");
    CHECK(WS_MAX_AUDIO_DURATION_MS == 14400000ull, "4 h duration cap");
    CHECK(WS_MAX_SAMPLES_16K == 230400000ull, "sample cap");
    CHECK(WS_FLAG_TRANSLATE == 1u && WS_FLAG_NO_SEGMENTS == 2u &&
              WS_FLAG_WORD_TIMES == 4u,
          "flag bits");
    CHECK(WS_CTX_FLAG_DTW == 1u, "DTW flag bit");

    /* Validation order on a NULL handle: argument checks first, then
     * the handle lookup reports NOT_FOUND — never a crash. */
    float four[4] = {0.f, 0.f, 0.f, 0.f};
    CHECK(ws_transcribe_pcm(0, NULL, 4, NULL, 0) == NULL, "NULL samples fail");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "NULL samples -> INVALID_ARG");
    CHECK(ws_transcribe_pcm(0, four, 0, NULL, 0) == NULL, "0 samples fail");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "0 samples -> INVALID_ARG");
    CHECK(ws_transcribe_pcm(0, four, 4, NULL, 0) == NULL, "NULL handle fails");
    CHECK(ws_last_error_code() == WS_ERR_NOT_FOUND, "NULL handle -> NOT_FOUND");
    CHECK(ws_transcribe_wav(0, "x.wav", NULL, 0) == NULL, "NULL handle wav fails");
    CHECK(ws_last_error_code() == WS_ERR_NOT_FOUND, "wav NULL handle -> NOT_FOUND");
    CHECK(ws_transcribe_wav(0, NULL, NULL, 0) == NULL, "NULL path fails");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "NULL path -> INVALID_ARG");

    /* Size/version tagging: a wrong struct_size is rejected. */
    ws_transcribe_options bad = o;
    bad.struct_size = 7;
    CHECK(ws_transcribe_wav_ex(0, "x.wav", NULL, &bad) == NULL, "bad size fails");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "bad size -> INVALID_ARG");
    bad = o;
    bad.version = 999;
    CHECK(ws_transcribe_wav_ex(0, "x.wav", NULL, &bad) == NULL, "bad version fails");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "bad version -> INVALID_ARG");

    /* Language syntax is checked before the model/path is touched. */
    CHECK(ws_transcribe_wav(0, "x.wav", "ENGLISH", 0) == NULL, "bad lang fails");
    CHECK(ws_last_error_code() == WS_ERR_INVALID_ARG, "bad lang -> INVALID_ARG");

    /* NULL opts means library defaults — still a documented failure
     * on a NULL handle, not a crash. */
    CHECK(ws_transcribe_wav_ex(0, "x.wav", NULL, NULL) == NULL, "NULL opts on NULL ctx");
    CHECK(ws_last_error_code() == WS_ERR_NOT_FOUND, "NULL opts handle lookup");

    ws_free_string(NULL); /* must be a no-op, not a crash */

    if (failures == 0) {
        printf("c_smoke --abi OK\n");
        return 0;
    }
    fprintf(stderr, "c_smoke --abi: %d failure(s)\n", failures);
    return 1;
}

static int run_full(const char *dll, const char *model, const char *wav)
{
    if (!load_dll(dll)) return 1;

    uint64_t ctx = ws_context_create(model);
    if (ctx == 0) {
        fprintf(stderr, "model load failed: %s\n", ws_last_error());
        return 1;
    }

    char *json = ws_transcribe_wav(ctx, wav, NULL, 0);
    CHECK(json != NULL, "transcription must succeed");
    if (json) {
        printf("transcript: %.160s...\n", json);
        CHECK(contains_ci(json, "fellow americans"), "JFK line present");
        CHECK(strstr(json, "\"language\"") != NULL, "language field");
        CHECK(strstr(json, "\"duration_ms\"") != NULL, "duration field");
        CHECK(strstr(json, "\"segments\"") != NULL, "segments by default");
        CHECK(strstr(json, "\"words\"") == NULL, "no words without the flag");
        ws_free_string(json);
    }

    ws_transcribe_options o;
    ws_transcribe_options_init(&o);
    o.flags = WS_FLAG_WORD_TIMES;
    json = ws_transcribe_wav_ex(ctx, wav, "en", &o);
    CHECK(json != NULL, "word-times transcription must succeed");
    if (json) {
        CHECK(strstr(json, "\"words\"") != NULL, "words present when requested");
        CHECK(strstr(json, "\"word\"") != NULL, "word entries");
        ws_free_string(json);
    }

    CHECK(ws_context_free(ctx) == WS_OK, "free succeeds");
    CHECK(ws_context_free(ctx) == WS_ERR_NOT_FOUND, "double free -> NOT_FOUND");

    if (failures == 0) {
        printf("c_smoke --full OK\n");
        return 0;
    }
    fprintf(stderr, "c_smoke --full: %d failure(s)\n", failures);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc >= 3 && strcmp(argv[1], "--abi") == 0) {
        return run_abi(argv[2], argc >= 4 ? argv[3] : NULL);
    }
    if (argc >= 5 && strcmp(argv[1], "--full") == 0) {
        return run_full(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr,
            "usage: c_smoke --abi <dll> [expected-version]\n"
            "       c_smoke --full <dll> <model> <wav>\n");
    return 2;
}
