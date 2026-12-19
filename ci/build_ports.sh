#!/bin/sh
# Require both ports and run the tests on the new images.
set -eu
cd "$(dirname "$0")/.."
export PYTHON="${PYTHON:-$(command -v python3)}"
for port in addons/gnu/awk-bwk addons/games/doom; do
    "$port/fetch.sh"
    "$port/build.sh"
done
test -s addons/gnu/awk-bwk/build/awk.bin
test -s addons/games/doom/build/doom.bin
"$PYTHON" -m pytest -q addons/gnu/awk-bwk/test_awk_smoke.py addons/games/doom/test_doom_smoke.py
