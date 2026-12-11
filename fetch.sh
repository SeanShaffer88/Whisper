#!/bin/sh
# Download the pinned upstream sources (and, on request, the test model)
# into vendor/ and verify SHA-256 against pins.txt.
# Sources are NEVER committed; vendor/ is gitignored.
#
# Usage:
#   ./fetch.sh                # sources + test model (historical behavior)
#   ./fetch.sh --source       # hash-pinned sources only (normal builds)
#   ./fetch.sh --model        # test model only (test jobs)
#   ./fetch.sh --source --model   # both (same as no arguments)
#
# Downloads are staged as vendor/<file>.part, verified, and only then
# moved over the final name, so an interrupted or mismatched download
# never clobbers an existing good copy. A file already on disk that
# matches the pin is kept as-is.
set -eu
cd "$(dirname "$0")"

WANT_SOURCE=0
WANT_MODEL=0
if [ "$#" -eq 0 ]; then
    WANT_SOURCE=1
    WANT_MODEL=1
fi
for arg in "$@"; do
    case "$arg" in
        --source) WANT_SOURCE=1 ;;
        --model) WANT_MODEL=1 ;;
        -h|--help)
            sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "fetch.sh: unknown argument: $arg (try --source / --model)" >&2
            exit 1
            ;;
    esac
done

# shellcheck disable=SC1091
. ./pins.txt
mkdir -p vendor

sha_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

# fetch URL FILE PINNED_SHA256 — keep an existing good copy, otherwise
# download to FILE.part, verify, then atomically replace.
fetch() {
    url="$1"; file="$2"; want="$3"
    dest="vendor/$file"
    if [ -f "$dest" ]; then
        got=$(sha_of "$dest")
        if [ "$got" = "$want" ]; then
            echo "verified $file ($got)"
            return 0
        fi
        echo "existing $file does not match the pin — replacing it" >&2
        rm -f "$dest"
    fi
    echo "downloading $url"
    rm -f "$dest.part"
    if ! curl -fL "$url" -o "$dest.part"; then
        echo "fetch.sh: download failed: $url" >&2
        rm -f "$dest.part"
        exit 1
    fi
    got=$(sha_of "$dest.part")
    if [ "$got" != "$want" ]; then
        echo "SHA-256 MISMATCH for $file" >&2
        echo "  pinned: $want" >&2
        echo "  actual: $got" >&2
        rm -f "$dest.part"
        exit 1
    fi
    mv "$dest.part" "$dest"
    echo "verified $file ($got)"
}

if [ "$WANT_SOURCE" = 1 ]; then
    fetch "$WHISPER_URL" "whisper-$WHISPER_VERSION.tar.gz" "$WHISPER_SHA256"
fi
if [ "$WANT_MODEL" = 1 ]; then
    fetch "$TEST_MODEL_URL" "$TEST_MODEL_NAME" "$TEST_MODEL_SHA256"
fi

if [ "$WANT_SOURCE" = 1 ]; then
    # Extract into a staging tree, validate it, and only then replace
    # vendor/src-whisper — a failed extraction never leaves a broken
    # tree where a good one was.
    rm -rf vendor/tmp-whisper
    mkdir -p vendor/tmp-whisper
    if ! tar -xzf "vendor/whisper-$WHISPER_VERSION.tar.gz" -C vendor/tmp-whisper; then
        echo "fetch.sh: extraction failed for vendor/whisper-$WHISPER_VERSION.tar.gz" >&2
        rm -rf vendor/tmp-whisper
        exit 1
    fi
    if [ ! -f "vendor/tmp-whisper/$WHISPER_DIR/CMakeLists.txt" ] ||
       [ ! -f "vendor/tmp-whisper/$WHISPER_DIR/include/whisper.h" ]; then
        echo "fetch.sh: extracted tree is missing CMakeLists.txt or include/whisper.h" >&2
        rm -rf vendor/tmp-whisper
        exit 1
    fi
    rm -rf vendor/src-whisper
    mv "vendor/tmp-whisper/$WHISPER_DIR" vendor/src-whisper
    rm -rf vendor/tmp-whisper
    # Tar extraction preserves the release-date mtime, which cargo's
    # build-script fingerprint can mistake for "unchanged" if a build ran
    # while the tree was absent. Stamp the header so the probe re-runs.
    touch vendor/src-whisper/include/whisper.h
    echo "sources ready in vendor/src-whisper"
fi
if [ "$WANT_MODEL" = 1 ]; then
    echo "test model at vendor/$TEST_MODEL_NAME"
fi
