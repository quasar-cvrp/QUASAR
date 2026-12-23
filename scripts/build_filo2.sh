#!/bin/bash
# FILO2 (Accorsi and Vigo, https://github.com/acco93/filo2) into filo2/build/filo2. Run from the
# repository root:
#     bash scripts/build_filo2.sh               # iteration-based build (deterministic given the seed)
#     TIMELIMIT=1 bash scripts/build_filo2.sh   # time-limit build, filo2/build-timelimit/filo2,
#                                               # for run.py --time-limit (not reproducible)
# Fetches only the pinned commit (the FILO2 repository also holds ~1.5 GB of results). The
# experiments of the paper use this commit with the default (iteration-based) build.
set -euo pipefail
FILO2_COMMIT=17b8f844b4779832d673b59d6ba28aedee1cba52
DEST=$(pwd)/filo2
if [ ! -f "$DEST/CMakeLists.txt" ]; then
    git init -q "$DEST"
    git -C "$DEST" fetch -q --depth 1 https://github.com/acco93/filo2.git "$FILO2_COMMIT"
    git -C "$DEST" checkout -q FETCH_HEAD
fi
if [ "${TIMELIMIT:-0}" = "1" ]; then
    BUILD=$DEST/build-timelimit; FLAGS="-DENABLE_TIMELIMIT=1"
else
    BUILD=$DEST/build; FLAGS=""
fi
mkdir -p "$BUILD"
cmake -S "$DEST" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release $FLAGS > /dev/null
cmake --build "$BUILD" -j > /dev/null
echo "built $BUILD/filo2"
