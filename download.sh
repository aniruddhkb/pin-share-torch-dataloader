#!/usr/bin/env bash
# Download and extract the Places365 validation set (256x256 JPEGs) and its label files.
#
#   ./download.sh
#
# Result, under ./data/places365/:
#   val_256/Places365_val_XXXXXXXX.jpg   36,500 images
#   places365_val.txt                    "<image name> <class idx>" per line (the targets)
#   categories_places365.txt             class names for the 365 indices
#   (also places365_train_standard.txt and places365_test.txt, from the same filelist tar)
#
# Safe to re-run: complete downloads are skipped, partial ones are resumed.
# The 26 GB train tar is deliberately not fetched.
set -euo pipefail

BASE_URL="https://data.csail.mit.edu/places/places365"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data/places365"

# name  expected-size-in-bytes (from the server's Content-Length)
VAL_TAR="val_256.tar";                       VAL_BYTES=525158400
LIST_TAR="filelist_places365-standard.tar";  LIST_BYTES=67498496
N_VAL_IMAGES=36500

mkdir -p "$DEST"
cd "$DEST"

fetch() {  # fetch <file> <expected bytes>
    local name="$1" want="$2" have=0
    [ -f "$name" ] && have=$(stat -c %s "$name")
    if [ "$have" -eq "$want" ]; then
        echo "[skip] $name already downloaded"
        return
    fi
    echo "[get ] $name ($have / $want bytes present)"
    curl --fail --location --retry 5 --retry-delay 5 --continue-at - --output "$name" "$BASE_URL/$name"
    have=$(stat -c %s "$name")
    if [ "$have" -ne "$want" ]; then
        echo "ERROR: $name is $have bytes, expected $want" >&2
        exit 1
    fi
}

fetch "$LIST_TAR" "$LIST_BYTES"
fetch "$VAL_TAR" "$VAL_BYTES"

if [ -f places365_val.txt ]; then
    echo "[skip] filelist already extracted"
else
    echo "[untar] $LIST_TAR"
    tar -xf "$LIST_TAR"
fi

n_have=0
[ -d val_256 ] && n_have=$(find val_256 -type f -name '*.jpg' | wc -l)
if [ "$n_have" -eq "$N_VAL_IMAGES" ]; then
    echo "[skip] $VAL_TAR already extracted ($n_have images)"
else
    echo "[untar] $VAL_TAR"
    tar -xf "$VAL_TAR"
    n_have=$(find val_256 -type f -name '*.jpg' | wc -l)
    if [ "$n_have" -ne "$N_VAL_IMAGES" ]; then
        echo "ERROR: found $n_have images in val_256/, expected $N_VAL_IMAGES" >&2
        exit 1
    fi
fi

echo "Done: $n_have validation images and labels in $DEST"
