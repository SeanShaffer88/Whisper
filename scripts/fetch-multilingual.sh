#!/bin/sh
# Download the hash-pinned MULTILINGUAL test fixture (ggml-tiny.bin)
# and verify it against pins.txt. Any translation or auto-detection
# claim in CI only runs after this check passes.
set -eu
cd "$(dirname "$0")/.."

# shellcheck disable=SC1091
. ./pins.txt
mkdir -p vendor

dest="vendor/$TEST_MODEL_MULTI_NAME"
if [ -f "$dest" ]; then
    got=$(sha256sum "$dest" | awk '{print $1}')
    if [ "$got" = "$TEST_MODEL_MULTI_SHA256" ]; then
        echo "verified $dest ($got)"
        exit 0
    fi
    echo "existing $dest does not match the pin — replacing it" >&2
    rm -f "$dest"
fi
echo "downloading $TEST_MODEL_MULTI_URL"
rm -f "$dest.part"
curl -fL "$TEST_MODEL_MULTI_URL" -o "$dest.part"
got=$(sha256sum "$dest.part" | awk '{print $1}')
if [ "$got" != "$TEST_MODEL_MULTI_SHA256" ]; then
    echo "SHA-256 MISMATCH for $dest" >&2
    echo "  pinned: $TEST_MODEL_MULTI_SHA256" >&2
    echo "  actual: $got" >&2
    rm -f "$dest.part"
    exit 1
fi
mv "$dest.part" "$dest"
echo "verified $dest ($got)"
