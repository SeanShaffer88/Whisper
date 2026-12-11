/* v0.1.1 client compatibility proof.
 *
 * A v0.1.1 client was compiled against the v0.1.1 header, which knew
 * ONLY: ws_version, ws_last_error, ws_last_error_code,
 * ws_context_create, ws_context_free, ws_transcribe_wav,
 * ws_free_string. This file re-declares exactly that surface by hand
 * (no v0.2 header, no options structs) and links it against the NEW
 * import library. If a v0.1.1 binary's call pattern broke, this fails.
 *
 *   c_compat_v011 <dll>                 # model-free link/API proof
 *   c_compat_v011 <dll> <model> <wav>   # full old-style transcription
 *
 * Built by CI and package.ps1 alongside c_smoke.c. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- exactly the v0.1.1 exported surface ---- */
typedef unsigned long long ws_v011_handle;
extern const char *ws_version(void);
extern const char *ws_last_error(void);
extern int ws_last_error_code(void);
extern ws_v011_handle ws_context_create(const char *model_path);
extern int ws_context_free(ws_v011_handle ctx);
extern char *ws_transcribe_wav(ws_v011_handle ctx, const char *wav_path,
                               const char *lang, unsigned int flags);
extern void ws_free_string(char *s);

#ifdef _WIN32
#include <windows.h>
static int load_dll(const char *path)
{
    HMODULE m = LoadLibraryA(path);
    if (!m) {
        fprintf(stderr, "LoadLibraryA(%s) failed: %lu\n", path, GetLastError());
        return 0;
    }
    return 1;
}
#else
#error "c_compat_v011 targets the shipped Windows DLL"
#endif

static int failures;
#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);       \
            failures++;                                                   \
        }                                                                 \
    } while (0)

int main(int argc, char **argv)
{
    if (argc != 2 && argc != 4) {
        fprintf(stderr, "usage: c_compat_v011 <dll> [model wav]\n");
        return 2;
    }
    if (!load_dll(argv[1])) return 1;

    const char *v = ws_version();
    CHECK(v != NULL && v[0] != '\0', "ws_version");
    printf("v0.1.1-style client sees ws_version() = %s\n", v ? v : "(null)");

    /* Old error API works on a fresh thread. */
    CHECK(ws_last_error_code() == 0, "fresh thread error code");
    (void)ws_last_error();

    /* Old create/free contract: documented failure, no crash. */
    CHECK(ws_context_create("no-such-model.bin") == 0, "missing model fails");
    CHECK(ws_last_error_code() == 3, "missing model -> NOT_FOUND");
    CHECK(ws_context_free(0) == 3, "free of unknown handle -> NOT_FOUND");

    if (argc == 4) {
        /* Full v0.1.1-style run: create, transcribe, free. */
        ws_v011_handle ctx = ws_context_create(argv[2]);
        if (ctx == 0) {
            fprintf(stderr, "model load failed: %s\n", ws_last_error());
            return 1;
        }
        char *json = ws_transcribe_wav(ctx, argv[3], NULL, 0);
        CHECK(json != NULL, "v0.1.1-style transcription");
        if (json) {
            /* ASCII lowercase scan for the JFK line. */
            const char *needle = "fellow americans";
            int found = 0;
            for (const char *p = json; *p; p++) {
                size_t i = 0;
                while (needle[i] && p[i]) {
                    char a = p[i], b = needle[i];
                    if (a >= 'A' && a <= 'Z') a += 32;
                    if (a != b) break;
                    i++;
                }
                if (!needle[i]) { found = 1; break; }
            }
            CHECK(found, "JFK line in v0.1.1-style transcript");
            ws_free_string(json);
        }
        CHECK(ws_context_free(ctx) == 0, "old-style free");
    }

    if (failures == 0) {
        printf("c_compat_v011 OK\n");
        return 0;
    }
    fprintf(stderr, "c_compat_v011: %d failure(s)\n", failures);
    return 1;
}
